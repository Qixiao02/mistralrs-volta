//! Worker threads for the CPU-bound loading steps (layer construction, page-locking the PLE table).

use candle_core::Result;
use std::thread::JoinHandle;

use super::thread_context::ThreadContext;

/// Overrides how many threads the loading steps use.
const LOAD_THREADS_ENV: &str = "MISTRALRS_V100_LOAD_THREADS";
const DEFAULT_LOAD_THREADS: usize = 8;

/// Loading workers that make the caller's current CUDA context theirs, so runtime-API work they issue (which follows
/// the thread's current context) lands on the caller's GPU.
pub(crate) fn load_pool() -> Result<LoadPool> {
    let threads = std::env::var(LOAD_THREADS_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_LOAD_THREADS);
    let context = ThreadContext::current()?;
    LoadPool::new(threads, context)
}

pub(crate) struct LoadPool {
    pool: Option<rayon::ThreadPool>,
    workers: Vec<JoinHandle<()>>,
}

impl LoadPool {
    fn new(threads: usize, context: ThreadContext) -> Result<Self> {
        let mut out = Self {
            pool: None,
            workers: Vec::with_capacity(threads),
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("v100-load-{i}"))
            .start_handler(move |_| {
                // A failure here resurfaces at the thread's first CUDA call.
                let _ = context.bind();
            })
            .spawn_handler(|worker| {
                let mut builder = std::thread::Builder::new();
                if let Some(name) = worker.name() {
                    builder = builder.name(name.to_owned());
                }
                if let Some(size) = worker.stack_size() {
                    builder = builder.stack_size(size);
                }
                out.workers.push(builder.spawn(move || worker.run())?);
                Ok(())
            })
            .build()
            .map_err(candle_core::Error::wrap)?;
        out.pool = Some(pool);
        Ok(out)
    }

    // Keeping ownership on the caller prevents a loading worker from joining its own pool.
    pub(crate) fn install<OP, R>(self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        self.pool
            .as_ref()
            .expect("loading pool is initialized")
            .install(op)
    }
}

impl Drop for LoadPool {
    fn drop(&mut self) {
        drop(self.pool.take());
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::RefCell,
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc, Arc, Condvar, Mutex,
        },
        time::Duration,
    };

    const TEST_THREADS: usize = 2;
    const TEST_TIMEOUT: Duration = Duration::from_secs(10);
    type ExitGate = Arc<(Mutex<bool>, Condvar)>;

    struct ExitState {
        completed: Arc<AtomicUsize>,
        gate: Option<(mpsc::Sender<()>, ExitGate)>,
    }

    impl Drop for ExitState {
        fn drop(&mut self) {
            if let Some((started, gate)) = self.gate.as_ref() {
                let _ = started.send(());
                let (lock, ready) = &**gate;
                drop(
                    ready
                        .wait_while(lock.lock().unwrap(), |released| !*released)
                        .unwrap(),
                );
            }
            self.completed.fetch_add(1, Ordering::SeqCst);
        }
    }

    thread_local! {
        static ON_EXIT: RefCell<Option<ExitState>> = const { RefCell::new(None) };
    }

    #[test]
    fn install_waits_for_worker_thread_local_cleanup() {
        let completed = Arc::new(AtomicUsize::new(0));
        let gate: ExitGate = Arc::new((Mutex::new(false), Condvar::new()));
        let (started, starts) = mpsc::channel();
        let (finished, finishes) = mpsc::channel();
        let thread_completed = Arc::clone(&completed);
        let thread_gate = Arc::clone(&gate);
        let caller = std::thread::spawn(move || {
            LoadPool::new(TEST_THREADS, ThreadContext::default())
                .unwrap()
                .install(|| {
                    rayon::broadcast(|_| {
                        ON_EXIT.with(|state| {
                            *state.borrow_mut() = Some(ExitState {
                                completed: Arc::clone(&thread_completed),
                                gate: Some((started.clone(), Arc::clone(&thread_gate))),
                            });
                        });
                    });
                });
            finished.send(()).unwrap();
        });
        let all_started = (0..TEST_THREADS).all(|_| starts.recv_timeout(TEST_TIMEOUT).is_ok());
        let returned_early = finishes.try_recv().is_ok();
        let (lock, ready) = &*gate;
        *lock.lock().unwrap() = true;
        ready.notify_all();
        let finished = returned_early || finishes.recv_timeout(TEST_TIMEOUT).is_ok();
        assert!(all_started);
        assert!(!returned_early);
        assert!(finished);
        caller.join().unwrap();
        assert_eq!(completed.load(Ordering::SeqCst), TEST_THREADS);
    }

    #[test]
    fn nested_loading_pools_join_inner_workers_before_outer_workers() {
        let (finished, finishes) = mpsc::channel();
        let caller = std::thread::spawn(move || {
            let outer = Arc::new(AtomicUsize::new(0));
            let inner = Arc::new(AtomicUsize::new(0));
            LoadPool::new(TEST_THREADS, ThreadContext::default())
                .unwrap()
                .install(|| {
                    rayon::broadcast(|_| {
                        ON_EXIT.with(|state| {
                            *state.borrow_mut() = Some(ExitState {
                                completed: Arc::clone(&outer),
                                gate: None,
                            });
                        });
                    });
                    LoadPool::new(TEST_THREADS, ThreadContext::default())
                        .unwrap()
                        .install(|| {
                            rayon::broadcast(|_| {
                                ON_EXIT.with(|state| {
                                    *state.borrow_mut() = Some(ExitState {
                                        completed: Arc::clone(&inner),
                                        gate: None,
                                    });
                                });
                            });
                        });
                    assert_eq!(inner.load(Ordering::SeqCst), TEST_THREADS);
                    assert_eq!(outer.load(Ordering::SeqCst), 0);
                });
            finished
                .send((inner.load(Ordering::SeqCst), outer.load(Ordering::SeqCst)))
                .unwrap();
        });
        assert_eq!(
            finishes.recv_timeout(TEST_TIMEOUT).unwrap(),
            (TEST_THREADS, TEST_THREADS)
        );
        caller.join().unwrap();
    }

    #[test]
    fn unwinding_install_joins_worker_threads() {
        let completed = Arc::new(AtomicUsize::new(0));
        let panic = std::panic::catch_unwind(|| {
            LoadPool::new(TEST_THREADS, ThreadContext::default())
                .unwrap()
                .install(|| {
                    rayon::broadcast(|_| {
                        ON_EXIT.with(|state| {
                            *state.borrow_mut() = Some(ExitState {
                                completed: Arc::clone(&completed),
                                gate: None,
                            });
                        });
                    });
                    panic!("loading operation panicked");
                });
        });
        assert!(panic.is_err());
        assert_eq!(completed.load(Ordering::SeqCst), TEST_THREADS);
    }
}
