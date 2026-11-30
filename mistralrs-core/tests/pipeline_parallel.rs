//! Process-level pieces of the pipeline link that only make sense on a host with real local sockets and shared files.

use std::io::{BufRead, Read, Write};
use std::time::Duration;

use mistralrs_core::pipeline_parallel::link::StageLinks;
use mistralrs_core::pipeline_parallel::PipelineStage;

const FRAMES: usize = 50;

fn stages(tag: &str) -> (PipelineStage, PipelineStage) {
    let session = format!("{tag}{}", std::process::id());
    (
        format!("0/2@{session}").parse().unwrap(),
        format!("1/2@{session}").parse().unwrap(),
    )
}

// The frame stream is written while a watchdog blocks on the idle connection: the same local socket cannot be read and
// written at once, so the watchdog must not share the frame stream, and it must see the neighbour close.
#[test]
fn a_stage_notices_its_neighbour_die_while_it_keeps_writing_frames() {
    let (first, second) = stages("alivetest");
    let upstream = std::thread::spawn(move || {
        let mut links = StageLinks::establish(&first).unwrap();
        let (mut writer, mut idle) = links.take_downstream().unwrap();
        let watchdog = std::thread::spawn(move || {
            let mut byte = [0u8; 1];
            idle.read(&mut byte).unwrap()
        });
        for _ in 0..FRAMES {
            writer.write_all(b"frame\n").unwrap();
            writer.flush().unwrap();
            std::thread::sleep(Duration::from_millis(2));
        }
        watchdog.join().unwrap()
    });

    let mut links = StageLinks::establish(&second).unwrap();
    let mut frames = links.take_frame_reader().unwrap();
    for _ in 0..FRAMES {
        let mut line = String::new();
        frames.read_line(&mut line).unwrap();
        assert_eq!(line, "frame\n");
    }
    // the neighbour dying closes the idle connection and nothing else
    drop(frames);
    drop(links);
    assert_eq!(upstream.join().unwrap(), 0);
}

#[cfg(unix)]
mod unix {
    use std::time::Duration;

    use mistralrs_core::pipeline_parallel::shm::{create_ring, open_ring, pid_alive};
    use mistralrs_core::pipeline_parallel::token::RingGeometry;

    #[test]
    fn records_cross_a_real_shared_file() {
        let session = format!("shmint{}", std::process::id()).parse().unwrap();
        let geometry = RingGeometry {
            slots: 4,
            slot_payload: 128,
        };
        let (writer, _file) = create_ring(&session, geometry).unwrap();
        let reader = open_ring(&session).unwrap();
        writer.publish(0, b"one").unwrap();
        writer.publish(1, b"two").unwrap();
        let first = reader
            .wait(0, Duration::from_secs(2), || pid_alive(writer.writer_pid()))
            .unwrap();
        assert_eq!(first, b"one".to_vec());
        assert_eq!(reader.try_read(1).unwrap().unwrap(), b"two".to_vec());
    }

    #[test]
    fn a_process_that_exited_but_was_not_reaped_is_not_alive() {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id();
        for _ in 0..100 {
            if !pid_alive(pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!pid_alive(pid));
        child.wait().unwrap();
    }
}
