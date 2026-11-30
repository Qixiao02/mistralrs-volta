use std::io::{Read, Write};
use std::thread::JoinHandle;

use anyhow::Context;
use interprocess::local_socket::traits::Listener;
use interprocess::local_socket::ListenerOptions;

use super::link::{connect_stream, ns_name};

/// Hands `payload` to the first process that connects to `name`, then stops listening. The listener exists when this
/// returns, so a peer that connects right away is not lost.
pub fn serve_payload(name: &str, payload: Vec<u8>) -> anyhow::Result<JoinHandle<()>> {
    let listener = ListenerOptions::new()
        .name(ns_name(name)?)
        .create_sync()
        .with_context(|| format!("cannot serve a mailbox handle at `{name}`"))?;
    let name = name.to_string();
    Ok(std::thread::spawn(move || {
        let served = listener
            .accept()
            .and_then(|mut stream| stream.write_all(&payload).and_then(|()| stream.flush()));
        if let Err(err) = served {
            tracing::error!("[pp] serving `{name}` failed: {err}");
        }
    }))
}

/// The `len` bytes a peer serves at `name`; waits for the peer to start listening.
pub fn fetch_payload(name: &str, len: usize) -> anyhow::Result<Vec<u8>> {
    let mut stream = connect_stream(name, "mailbox handle server")?;
    let mut payload = vec![0u8; len];
    stream
        .read_exact(&mut payload)
        .with_context(|| format!("reading the mailbox handle from `{name}`"))?;
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_payload_reaches_the_first_client() {
        let name = format!("mistralrs_pp.rendezvous_test.{}", std::process::id());
        let payload = (0..96u8).collect::<Vec<_>>();
        let server = serve_payload(&name, payload.clone()).unwrap();
        assert_eq!(fetch_payload(&name, 96).unwrap(), payload);
        server.join().unwrap();
    }
}
