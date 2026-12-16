//! Peak live heap while loading a profile (native, counting allocator):
//! `cargo run --release -p v8-profile-parser --example mem -- fixtures/huge.cpuprofile`
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(l.size(), Relaxed) + l.size();
        PEAK.fetch_max(live, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        // old and new block coexist during a moving realloc
        let live = LIVE.fetch_add(new, Relaxed) + new;
        PEAK.fetch_max(live, Relaxed);
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn mb(n: usize) -> String {
    format!("{} MB", n >> 20)
}

fn main() {
    use std::io::Read;
    let path = std::env::args().nth(1).expect("usage: mem <profile>");
    let size = std::fs::metadata(&path).unwrap().len() as usize;
    let mut f = std::fs::File::open(&path).unwrap();
    let t0 = std::time::Instant::now();
    let mut parser = v8_profile_parser::CpuProfileParser::new();
    let mut chunk = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut chunk).unwrap();
        if n == 0 {
            break;
        }
        parser.write(&chunk[..n]).unwrap();
    }
    println!(
        "after parse ({:?}): live {} peak {}",
        t0.elapsed(),
        mb(LIVE.load(Relaxed)),
        mb(PEAK.load(Relaxed))
    );
    let t1 = std::time::Instant::now();
    let model = parser.finish().unwrap();
    println!("build: {:?}", t1.elapsed());
    println!(
        "after model: live {} peak {} (file {})",
        mb(LIVE.load(Relaxed)),
        mb(PEAK.load(Relaxed)),
        mb(size)
    );
    drop(model);
}
