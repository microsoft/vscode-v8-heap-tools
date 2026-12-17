//! Thread kinds, labels and the inspected page's main thread, following
//! DevTools (`MetaHandler`, `RendererHandler`, `Threads.ts`, `ThreadAppender`).

use serde::Serialize;

use super::event::{TraceBuilder, TraceFrame};

/// Protocol `ITraceThread.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ThreadKind {
    Main,
    Worker,
    Compositor,
    Raster,
    Gpu,
    Browser,
    Node,
    Other,
}

/// The page's main frame, as DevTools determines it from
/// TracingStartedInBrowser / FrameCommittedInBrowser.
#[derive(Debug, Default)]
pub(crate) struct MainFrame {
    pub id: Option<String>,
    pub url: Option<String>,
    /// Renderer pids that hosted the main frame.
    pub pids: Vec<i64>,
    /// Renderer pid -> first non-about:blank url it rendered.
    pub process_urls: Vec<(i64, String)>,
}

impl MainFrame {
    pub fn detect(b: &TraceBuilder) -> MainFrame {
        let frames = &b.started_frames;
        let has_primary = frames.iter().any(|f| f.is_in_primary_main_frame.is_some())
            && frames.iter().any(|f| f.is_outermost_main_frame.is_some());
        let has_outermost = frames.iter().any(|f| f.is_outermost_main_frame.is_some());
        let main: Option<&TraceFrame> = if has_primary {
            frames.iter().find(|f| {
                f.is_in_primary_main_frame == Some(true) && f.is_outermost_main_frame == Some(true)
            })
        } else if has_outermost {
            frames
                .iter()
                .rev()
                .find(|f| f.is_outermost_main_frame == Some(true))
        } else {
            frames
                .iter()
                .rev()
                .find(|f| f.parent.is_none() && !f.url.is_empty())
        };
        let mut out = MainFrame {
            id: main.map(|f| f.frame.clone()),
            ..Default::default()
        };
        let all = || b.started_frames.iter().chain(&b.committed_frames);
        for f in all() {
            let Some(pid) = f.process_id.map(|p| p.0 as i64) else {
                continue;
            };
            if Some(&f.frame) == out.id.as_ref() {
                if !out.pids.contains(&pid) {
                    out.pids.push(pid);
                }
                if !f.url.is_empty() && (f.url != "about:blank" || out.url.is_none()) {
                    out.url = Some(f.url.clone());
                }
            }
            if !f.url.is_empty() {
                match out.process_urls.iter_mut().find(|(p, _)| *p == pid) {
                    Some((_, url)) if url == "about:blank" => *url = f.url.clone(),
                    Some(_) => {}
                    None => out.process_urls.push((pid, f.url.clone())),
                }
            }
        }
        out
    }

    fn process_url(&self, pid: i64) -> Option<&str> {
        self.process_urls
            .iter()
            .find(|(p, _)| *p == pid)
            .map(|(_, u)| u.as_str())
    }
}

pub(crate) fn classify(name: &str, _process_name: &str, is_node: bool) -> ThreadKind {
    if is_node {
        ThreadKind::Node
    } else if name == "CrRendererMain" {
        ThreadKind::Main
    } else if name.contains("Worker thread") || name.starts_with("DedicatedWorker") {
        ThreadKind::Worker
    } else if name.starts_with("CompositorTileWorker") {
        ThreadKind::Raster
    } else if name == "Compositor" || name == "VizCompositorThread" {
        ThreadKind::Compositor
    } else if name == "CrGpuMain" {
        ThreadKind::Gpu
    } else if name == "CrBrowserMain" {
        ThreadKind::Browser
    } else {
        ThreadKind::Other
    }
}

pub(crate) fn label(
    kind: ThreadKind,
    name: &str,
    tid: i64,
    pid: i64,
    main: &MainFrame,
    worker_url: Option<&str>,
) -> String {
    match kind {
        ThreadKind::Main if main.pids.contains(&pid) => match &main.url {
            Some(url) => format!("Main — {url}"),
            None => "Main".into(),
        },
        ThreadKind::Main => match main.process_url(pid) {
            Some(url) => format!("Frame — {url}"),
            None => "Renderer main thread".into(),
        },
        ThreadKind::Worker => match worker_url {
            Some(url) => format!("Worker — {url}"),
            None if name.starts_with("ServiceWorker") => "Service Worker".into(),
            None => "Dedicated Worker".into(),
        },
        ThreadKind::Raster => "Raster".into(),
        ThreadKind::Compositor if name == "VizCompositorThread" => "Viz compositor".into(),
        ThreadKind::Compositor => "Compositor".into(),
        ThreadKind::Gpu => "GPU".into(),
        ThreadKind::Browser => "Browser".into(),
        ThreadKind::Node if name == "JavaScriptMainThread" => "Node.js — main thread".into(),
        ThreadKind::Node if !name.is_empty() => format!("Node.js — {name}"),
        _ if !name.is_empty() => name.to_string(),
        _ => format!("Thread {tid}"),
    }
}

/// Track order, like DevTools: main frame, other frames, workers, raster,
/// then everything else.
pub(crate) fn order(kind: ThreadKind, name: &str, pid: i64, main: &MainFrame) -> u32 {
    match kind {
        ThreadKind::Main if main.pids.contains(&pid) => 0,
        ThreadKind::Node if name == "JavaScriptMainThread" => 0,
        ThreadKind::Main => 1,
        ThreadKind::Worker => 3,
        ThreadKind::Raster => 4,
        ThreadKind::Compositor => 5,
        ThreadKind::Gpu => 6,
        ThreadKind::Browser => 7,
        ThreadKind::Node => 8,
        ThreadKind::Other if name.starts_with("ThreadPool") => 9,
        ThreadKind::Other => 10,
    }
}
