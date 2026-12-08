use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use async_channel::Sender;
use rocksdb::{Options, DB};
use tidehunter::config::Config;
use tidehunter::db::Db;
use tidehunter::metrics::Metrics;

struct BoundedQueue<T> {
    inner: VecDeque<Vec<T>>,
    capacity: usize,
}

impl<T> BoundedQueue<T> {
    fn new(capacity: usize) -> Self {
        Self { inner: VecDeque::with_capacity(capacity), capacity }
    }

    fn push(&mut self, item: Vec<T>) {
        if self.inner.len() == self.capacity {
            self.inner.pop_front();
        }
        self.inner.push_back(item);
    }

    fn contains(&self, t: &T) -> bool where T: PartialEq,
    {
        self.inner.iter().any(|v| v.contains(t))
    }

    fn push_item(&mut self, item: T) {
        match self.inner.back_mut() {
            Some(v) => v.push(item),
            None => self.push(vec![item]),
        }
    }

    fn push_items(&mut self, item: Vec<T>) {
        match self.inner.back_mut() {
            Some(v) => v.extend(item),
            None => self.push(item),
        }
    }
}

pub struct SharedQueue<T> {
    inner: Arc<RwLock<BoundedQueue<T>>>
}

impl<T> Clone for SharedQueue<T> {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner) }
    }
}

impl<T> SharedQueue<T> {
    pub fn new(capacity: usize) -> SharedQueue<T> {
        Self { inner: Arc::new(RwLock::new(BoundedQueue::new(capacity))) }
    }

    pub fn push(&self, item: Vec<T>) {
        self.inner.write().unwrap().push(item);
    }

    pub fn contains(&self, t: &T) -> bool
    where
        T: PartialEq,
    {
        self.inner.read().unwrap().contains(t)
    }

    pub fn push_item(&self, item: T) {
        self.inner.write().unwrap().push_item(item);
    }

    pub fn push_items(&self, item: Vec<T>) {
        self.inner.write().unwrap().push_items(item);
    }
}

pub fn load_from_path(db_path: PathBuf, task_sender: Sender<Vec<u8>>) {
    tokio::task::spawn_blocking( move || {
        let mut opts = Options::default();
        opts.create_if_missing(false);

        let rocks_success = match DB::list_cf(&opts, &db_path) {
            Ok(cf_names) => {
                if let Ok(db) = DB::open_cf(&opts, &db_path, &cf_names) {
                    if let Some(cf) = db.cf_handle("blocks") {
                        for item in db.iterator_cf(cf, rocksdb::IteratorMode::Start) {
                            let (_key, value) = match item {
                                Ok(kv) => kv,
                                Err(e) => {
                                    eprintln!("RocksDB iterator error: {}", e);
                                    break;
                                }
                            };
                            let _ = task_sender.send_blocking(value.to_vec());
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            Err(_) => false,
        };

        if rocks_success {
            return;
        }

        eprintln!("RocksDB read failed, trying tidehunter...");

        match Db::load_key_shape(&db_path) {
            Ok(key_shape) => {
                match Db::open(&db_path, key_shape, Arc::new(Config::default()), Metrics::new()) {
                    Ok(db) => {
                        if let Some(ks) = db.try_ks("blocks") {
                            let mut iter = db.iterator(ks);

                            while let Some(entry) = iter.next() {
                                match entry {
                                    Ok((key, value)) => {
                                        let _ = task_sender.send_blocking(value.to_vec());
                                    }
                                    Err(e) => {
                                        eprintln!("[warn] entry load failed with {:?}", e);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    });
}
