use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use interprocess::local_socket::traits::{Listener, Stream};
use interprocess::local_socket::{
    GenericNamespaced, ListenerOptions, Name, RecvHalf, SendHalf, Stream as LocalStream, ToNsName,
};
use serde::{Deserialize, Serialize};

use super::stage::{PipelineStage, SessionName};
use super::{pipeline_stage, RENDEZVOUS_TIMEOUT};

const CONNECT_RETRY: Duration = Duration::from_millis(50);

/// Kinds of named endpoint a deployment opens; the name is `mistralrs_pp.<session>.<kind>.<stage>[.<rank>]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// Stage s master listens for stage s+1's master.
    Link,
    /// A second connection between the same pair that carries nothing and only closes when a master dies.
    Alive,
    /// Rank r of stage s serves its mailbox handle to rank r of stage s-1.
    Mailbox,
}

impl Endpoint {
    fn label(self) -> &'static str {
        match self {
            Self::Link => "link",
            Self::Alive => "alive",
            Self::Mailbox => "mbox",
        }
    }
}

/// Pure, so both ends of a rendezvous agree on the string without talking.
pub fn endpoint_name(
    session: &SessionName,
    kind: Endpoint,
    stage: usize,
    rank: Option<usize>,
) -> String {
    let mut name = format!("mistralrs_pp.{session}.{}.{stage}", kind.label());
    if let Some(rank) = rank {
        name.push_str(&format!(".{rank}"));
    }
    name
}

pub(super) fn ns_name(name: &str) -> anyhow::Result<Name<'static>> {
    Ok(name.to_string().to_ns_name::<GenericNamespaced>()?)
}

/// What both neighbours must agree on before any step runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageHello {
    pub protocol: u32,
    pub session: String,
    pub count: usize,
    pub num_layers: usize,
    pub layer_ranges: Vec<(usize, usize)>,
    pub tp_size: usize,
    pub handoff: Vec<(String, String, usize)>,
    pub max_rows: usize,
    pub model: String,
}

impl StageHello {
    pub fn describe_difference(&self, other: &Self) -> Option<String> {
        macro_rules! diff {
            ($($field:ident),*) => {
                $(if self.$field != other.$field {
                    return Some(format!(
                        "{} is {:?} here and {:?} there", stringify!($field), self.$field, other.$field
                    ));
                })*
            };
        }
        diff!(
            protocol,
            session,
            count,
            num_layers,
            layer_ranges,
            tp_size,
            handoff,
            max_rows,
            model
        );
        None
    }
}

#[derive(Serialize, Deserialize)]
enum ControlMsg {
    Min(u64),
    Hello(StageHello),
}

struct Neighbour {
    reader: BufReader<RecvHalf>,
    writer: BufWriter<SendHalf>,
}

impl Neighbour {
    fn new(stream: LocalStream) -> Self {
        let (recv, send) = stream.split();
        Self {
            reader: BufReader::new(recv),
            writer: BufWriter::new(send),
        }
    }

    fn send(&mut self, msg: &ControlMsg) -> anyhow::Result<()> {
        let mut line = serde_json::to_string(msg)?;
        line.push('\n');
        self.writer.write_all(line.as_bytes())?;
        self.writer.flush().context("stage link write")
    }

    fn receive(&mut self) -> anyhow::Result<ControlMsg> {
        let mut line = String::new();
        if self
            .reader
            .read_line(&mut line)
            .context("stage link read")?
            == 0
        {
            bail!("the neighbouring stage closed the link");
        }
        serde_json::from_str(&line).with_context(|| format!("unreadable stage message {line:?}"))
    }
}

/// The links from this stage's master to its neighbours' masters; only tensor-parallel rank 0 holds them.
///
/// A local socket must not be read and written at the same time (the crate refuses, for named-pipe portability), so
/// liveness rides on its own idle connection per neighbour instead of on the frame stream.
pub struct StageLinks {
    stage: PipelineStage,
    up: Option<Neighbour>,
    down: Option<Neighbour>,
    /// Held open so the previous stage sees this one die; nothing is ever sent on it.
    _up_alive: Option<LocalStream>,
    down_alive: Option<LocalStream>,
}

fn connect_with_retry(name: &str, what: &str) -> anyhow::Result<LocalStream> {
    let start = Instant::now();
    loop {
        match LocalStream::connect(ns_name(name)?) {
            Ok(stream) => return Ok(stream),
            Err(err) if start.elapsed() > RENDEZVOUS_TIMEOUT => {
                bail!("no {what} appeared at `{name}` within {RENDEZVOUS_TIMEOUT:?}: {err}")
            }
            Err(_) => std::thread::sleep(CONNECT_RETRY),
        }
    }
}

pub(super) fn connect_stream(name: &str, what: &str) -> anyhow::Result<LocalStream> {
    connect_with_retry(name, what)
}

impl StageLinks {
    /// Listens for the downstream neighbour, connects to the upstream one, then accepts; blocks until both exist.
    pub fn establish(stage: &PipelineStage) -> anyhow::Result<Self> {
        let session = stage.session();
        let listen = |kind| {
            stage
                .downstream()
                .map(|_| {
                    let name = endpoint_name(session, kind, stage.index(), None);
                    ListenerOptions::new()
                        .name(ns_name(&name)?)
                        .create_sync()
                        .with_context(|| format!("cannot listen for the next stage at `{name}`"))
                })
                .transpose()
        };
        let listener = listen(Endpoint::Link)?;
        let alive_listener = listen(Endpoint::Alive)?;
        let connect = |kind| {
            stage
                .upstream()
                .map(|upstream| {
                    let name = endpoint_name(session, kind, upstream, None);
                    connect_with_retry(&name, "previous stage")
                })
                .transpose()
        };
        let up = connect(Endpoint::Link)?.map(Neighbour::new);
        let up_alive = connect(Endpoint::Alive)?;
        let accept = |listener: Option<interprocess::local_socket::Listener>| {
            listener
                .map(|listener| listener.accept())
                .transpose()
                .context("accepting the next stage")
        };
        let down = accept(listener)?.map(Neighbour::new);
        let down_alive = accept(alive_listener)?;
        tracing::info!("[pp] stage {} linked to its neighbours", stage.index());
        Ok(Self {
            stage: stage.clone(),
            up,
            down,
            _up_alive: up_alive,
            down_alive,
        })
    }

    fn neighbours(&mut self) -> impl Iterator<Item = &mut Neighbour> {
        self.up.iter_mut().chain(self.down.iter_mut())
    }

    /// Smallest `local` over every stage; all stage masters call this together.
    pub fn all_min(&mut self, local: u64) -> anyhow::Result<u64> {
        let mut smallest = local;
        for _ in 1..self.stage.count() {
            for neighbour in self.neighbours() {
                neighbour.send(&ControlMsg::Min(smallest))?;
            }
            for neighbour in self.neighbours() {
                match neighbour.receive()? {
                    ControlMsg::Min(theirs) => smallest = smallest.min(theirs),
                    ControlMsg::Hello(_) => bail!("a stage sent its hello where a minimum was due"),
                }
            }
        }
        Ok(smallest)
    }

    /// Fails unless both neighbours describe the same pipeline.
    pub fn hello(&mut self, mine: &StageHello) -> anyhow::Result<()> {
        for neighbour in self.neighbours() {
            neighbour.send(&ControlMsg::Hello(mine.clone()))?;
        }
        for neighbour in self.neighbours() {
            match neighbour.receive()? {
                ControlMsg::Hello(theirs) => {
                    if let Some(difference) = mine.describe_difference(&theirs) {
                        bail!("pipeline stages disagree: {difference}");
                    }
                }
                ControlMsg::Min(_) => bail!("a stage sent a minimum where its hello was due"),
            }
        }
        Ok(())
    }

    /// The streams to the next stage once the startup exchanges are done: frames go out on the writer, and the idle
    /// stream only ever shows the neighbour closing its end, which is how a dead stage is noticed.
    pub fn take_downstream(&mut self) -> Option<(BufWriter<SendHalf>, LocalStream)> {
        let writer = self.down.take()?.writer;
        Some((writer, self.down_alive.take()?))
    }

    /// The stream frames arrive on from the previous stage.
    pub fn take_frame_reader(&mut self) -> Option<BufReader<RecvHalf>> {
        self.up.take().map(|neighbour| neighbour.reader)
    }
}

static LINKS: Mutex<Option<StageLinks>> = Mutex::new(None);

/// Runs `f` on this process's links, establishing them on first use. Tensor-parallel rank 0 of each stage only.
pub fn with_links<R>(f: impl FnOnce(&mut StageLinks) -> anyhow::Result<R>) -> anyhow::Result<R> {
    let stage = pipeline_stage().context("this process has no pipeline stage")?;
    let mut links = LINKS
        .lock()
        .map_err(|_| anyhow::anyhow!("stage links mutex poisoned"))?;
    if links.is_none() {
        *links = Some(StageLinks::establish(stage)?);
    }
    f(links.as_mut().expect("links were just established"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline_parallel::PIPELINE_PROTOCOL_VERSION;

    fn session(name: &str) -> SessionName {
        name.parse().unwrap()
    }

    #[test]
    fn endpoint_names_are_unique_per_kind_stage_and_rank() {
        let s = session("run1");
        let names = [
            endpoint_name(&s, Endpoint::Link, 0, None),
            endpoint_name(&s, Endpoint::Link, 1, None),
            endpoint_name(&s, Endpoint::Mailbox, 1, Some(0)),
            endpoint_name(&s, Endpoint::Mailbox, 1, Some(1)),
            endpoint_name(&session("run2"), Endpoint::Link, 0, None),
        ];
        assert_eq!(names[0], "mistralrs_pp.run1.link.0");
        assert_eq!(names[3], "mistralrs_pp.run1.mbox.1.1");
        let unique = names.iter().collect::<std::collections::HashSet<_>>();
        assert_eq!(unique.len(), names.len());
    }

    fn hello() -> StageHello {
        StageHello {
            protocol: PIPELINE_PROTOCOL_VERSION,
            session: "run1".to_string(),
            count: 2,
            num_layers: 28,
            layer_ranges: vec![(0, 14), (14, 28)],
            tp_size: 2,
            handoff: vec![("hidden".to_string(), "F16".to_string(), 1024)],
            max_rows: 4096,
            model: "qwen3".to_string(),
        }
    }

    #[test]
    fn hello_differences_name_the_field() {
        let mine = hello();
        assert_eq!(mine.describe_difference(&hello()), None);
        let mut other = hello();
        other.tp_size = 4;
        let text = mine.describe_difference(&other).unwrap();
        assert!(
            text.contains("tp_size") && text.contains('2') && text.contains('4'),
            "{text}"
        );
        let mut other = hello();
        other.layer_ranges = vec![(0, 10), (10, 28)];
        assert!(mine
            .describe_difference(&other)
            .unwrap()
            .contains("layer_ranges"));
    }

    #[test]
    fn two_stages_exchange_minimums_and_hellos_over_a_real_socket() {
        let unique = format!("linktest{}", std::process::id());
        let first: PipelineStage = format!("0/2@{unique}").parse().unwrap();
        let second: PipelineStage = format!("1/2@{unique}").parse().unwrap();
        let upstream = std::thread::spawn(move || {
            let mut links = StageLinks::establish(&first).unwrap();
            let min = links.all_min(90).unwrap();
            links.hello(&hello()).unwrap();
            min
        });
        let mut links = StageLinks::establish(&second).unwrap();
        let min = links.all_min(70).unwrap();
        links.hello(&hello()).unwrap();
        assert_eq!(min, 70);
        assert_eq!(upstream.join().unwrap(), 70);
    }

    #[test]
    fn a_mismatched_hello_is_refused() {
        let unique = format!("hellotest{}", std::process::id());
        let first: PipelineStage = format!("0/2@{unique}").parse().unwrap();
        let second: PipelineStage = format!("1/2@{unique}").parse().unwrap();
        let upstream = std::thread::spawn(move || {
            let mut links = StageLinks::establish(&first).unwrap();
            links.hello(&hello()).unwrap_err().to_string()
        });
        let mut links = StageLinks::establish(&second).unwrap();
        let mut other = hello();
        other.model = "other".to_string();
        let mine = links.hello(&other).unwrap_err().to_string();
        assert!(mine.contains("model"), "{mine}");
        assert!(upstream.join().unwrap().contains("model"));
    }

    #[test]
    fn minimums_propagate_across_three_stages() {
        let unique = format!("chaintest{}", std::process::id());
        let values = [50u64, 30, 40];
        let handles = (0..3)
            .map(|index| {
                let stage: PipelineStage = format!("{index}/3@{unique}").parse().unwrap();
                std::thread::spawn(move || {
                    let mut links = StageLinks::establish(&stage).unwrap();
                    links.all_min(values[index]).unwrap()
                })
            })
            .collect::<Vec<_>>();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), 30);
        }
    }
}
