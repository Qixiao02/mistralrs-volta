use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use memmap2::{Mmap, MmapMut};

use super::stage::SessionName;
use super::token::{RingGeometry, RingRegion, TokenRing};
use super::RENDEZVOUS_TIMEOUT;

const SHM_DIR: &str = "/dev/shm";
const OPEN_RETRY: Duration = Duration::from_millis(50);

/// A shared file mapping a token ring lives in.
enum Mapping {
    Writable(MmapMut),
    Readable(Mmap),
}

struct MappedRegion(Mapping);

impl RingRegion for MappedRegion {
    fn base(&self) -> *mut u8 {
        match &self.0 {
            Mapping::Writable(map) => map.as_ptr() as *mut u8,
            Mapping::Readable(map) => map.as_ptr() as *mut u8,
        }
    }

    fn len(&self) -> usize {
        match &self.0 {
            Mapping::Writable(map) => map.len(),
            Mapping::Readable(map) => map.len(),
        }
    }
}

/// Where a session's token ring file lives; `/dev/shm` keeps it in memory, any other temp dir still works.
pub fn ring_path(session: &SessionName) -> PathBuf {
    let dir = if Path::new(SHM_DIR).is_dir() {
        PathBuf::from(SHM_DIR)
    } else {
        std::env::temp_dir()
    };
    dir.join(format!("mistralrs_pp.{session}.tokens"))
}

/// Removes the ring file when the writer shuts down cleanly.
pub struct RingFile(PathBuf);

impl Drop for RingFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Whether process `pid` is running; a ring whose writer is gone is stale.
pub fn pid_alive(pid: u32) -> bool {
    let Ok(raw) = i32::try_from(pid) else {
        return false;
    };
    // Safety: signal 0 only checks that the process exists.
    let result = unsafe { libc::kill(raw, 0) };
    let exists = result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
    exists && !is_zombie(pid)
}

/// A killed process stays a zombie until its parent reaps it, and signal 0 still succeeds on it.
fn is_zombie(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|stat| {
            stat.rsplit_once(')')
                .and_then(|(_, rest)| rest.trim_start().chars().next())
        })
        .is_some_and(|state| matches!(state, 'Z' | 'X'))
}

/// Writer side: replaces any stale file and initialises a fresh ring in it.
pub fn create_ring(
    session: &SessionName,
    geometry: RingGeometry,
) -> anyhow::Result<(TokenRing, RingFile)> {
    create_ring_owned_by(session, geometry, std::process::id())
}

fn create_ring_owned_by(
    session: &SessionName,
    geometry: RingGeometry,
    writer_pid: u32,
) -> anyhow::Result<(TokenRing, RingFile)> {
    let path = ring_path(session);
    match std::fs::remove_file(&path) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => bail!("cannot replace the token ring at {}: {err}", path.display()),
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .with_context(|| format!("cannot create the token ring at {}", path.display()))?;
    file.set_len(geometry.total_bytes() as u64)?;
    // Safety: the file is private to this deployment and only ever accessed through atomics.
    let map = unsafe { MmapMut::map_mut(&file)? };
    let ring = TokenRing::create(
        Box::new(MappedRegion(Mapping::Writable(map))),
        geometry,
        writer_pid,
    )?;
    Ok((ring, RingFile(path)))
}

/// Reader side: waits for a live writer's ring; a leftover file from a dead writer is ignored.
pub fn open_ring(session: &SessionName) -> anyhow::Result<TokenRing> {
    let path = ring_path(session);
    let start = Instant::now();
    loop {
        if let Some(ring) = try_open_ring(&path) {
            return Ok(ring);
        }
        if start.elapsed() > RENDEZVOUS_TIMEOUT {
            bail!(
                "no live token ring appeared at {} within {RENDEZVOUS_TIMEOUT:?}",
                path.display()
            );
        }
        std::thread::sleep(OPEN_RETRY);
    }
}

fn try_open_ring(path: &Path) -> Option<TokenRing> {
    let file = OpenOptions::new().read(true).open(path).ok()?;
    // Safety: read-only view of a file that is only ever accessed through atomics.
    let map = unsafe { Mmap::map(&file).ok()? };
    let ring = TokenRing::open(Box::new(MappedRegion(Mapping::Readable(map)))).ok()?;
    pid_alive(ring.writer_pid()).then_some(ring)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(tag: &str) -> SessionName {
        format!("{tag}{}", std::process::id()).parse().unwrap()
    }

    #[test]
    fn a_ring_in_a_shared_file_carries_records_to_a_reader() {
        let session = session("shmtest");
        let geometry = RingGeometry {
            slots: 4,
            slot_payload: 256,
        };
        let (writer, guard) = create_ring(&session, geometry).unwrap();
        let reader = open_ring(&session).unwrap();
        assert_eq!(reader.geometry(), geometry);
        assert_eq!(reader.writer_pid(), std::process::id());
        writer.publish(0, b"hello").unwrap();
        assert_eq!(reader.try_read(0).unwrap().unwrap(), b"hello".to_vec());
        drop(guard);
        assert!(!ring_path(&session).exists());
    }

    #[test]
    fn a_leftover_ring_whose_writer_died_is_not_opened() {
        let session = session("stale");
        let geometry = RingGeometry {
            slots: 2,
            slot_payload: 64,
        };
        // a pid above any real pid limit names no process
        let (_ring, guard) = create_ring_owned_by(&session, geometry, 0x7fff_fff0).unwrap();
        assert!(!pid_alive(0x7fff_fff0));
        assert!(try_open_ring(&ring_path(&session)).is_none());
        drop(guard);
        let (_ring, guard) = create_ring(&session, geometry).unwrap();
        assert!(pid_alive(std::process::id()));
        assert!(try_open_ring(&ring_path(&session)).is_some());
        drop(guard);
    }

    #[test]
    fn an_unreaped_dead_process_does_not_count_as_alive() {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = child.id();
        // the child exits at once but stays a zombie until it is waited for
        for _ in 0..100 {
            if !pid_alive(pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!pid_alive(pid));
        child.wait().unwrap();
    }

    #[test]
    fn creating_replaces_a_stale_file() {
        let session = session("replace");
        let geometry = RingGeometry {
            slots: 2,
            slot_payload: 64,
        };
        let (first, guard) = create_ring(&session, geometry).unwrap();
        first.publish(0, b"old").unwrap();
        std::mem::forget(guard);
        let (second, guard) = create_ring(&session, geometry).unwrap();
        let reader = open_ring(&session).unwrap();
        assert_eq!(reader.try_read(0).unwrap(), None);
        second.publish(0, b"new").unwrap();
        assert_eq!(reader.try_read(0).unwrap().unwrap(), b"new".to_vec());
        drop(guard);
    }
}
