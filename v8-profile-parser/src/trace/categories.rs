//! Event name to [`TraceCategory`], following the DevTools Performance panel
//! (devtools-frontend `models/trace/Styles.ts`, `maybeInitSylesMap`), with GC
//! split out into its own category.

use serde::Serialize;

/// Mirrors protocol `TraceCategory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[repr(u8)]
pub enum TraceCategory {
    Scripting = 0,
    Rendering = 1,
    Painting = 2,
    Loading = 3,
    GC = 4,
    /// Browser/system work (DevTools' "other" category, shown as "System").
    System = 5,
    GPU = 6,
    Idle = 7,
    Other = 8,
}

pub const CATEGORY_COUNT: usize = 9;

impl TraceCategory {
    /// All categories, indexed by their value.
    pub const ALL: [TraceCategory; CATEGORY_COUNT] = [
        TraceCategory::Scripting,
        TraceCategory::Rendering,
        TraceCategory::Painting,
        TraceCategory::Loading,
        TraceCategory::GC,
        TraceCategory::System,
        TraceCategory::GPU,
        TraceCategory::Idle,
        TraceCategory::Other,
    ];

    pub fn label(self) -> &'static str {
        match self {
            TraceCategory::Scripting => "Scripting",
            TraceCategory::Rendering => "Rendering",
            TraceCategory::Painting => "Painting",
            TraceCategory::Loading => "Loading",
            TraceCategory::GC => "GC",
            TraceCategory::System => "System",
            TraceCategory::GPU => "GPU",
            TraceCategory::Idle => "Idle",
            TraceCategory::Other => "Other",
        }
    }
}

/// GC events: DevTools files MinorGC/MajorGC/GCEvent/CppGC/BlinkGC under
/// scripting and the `V8.GC_*` phases under "System"; they all go to GC here.
fn is_gc(name: &str) -> bool {
    matches!(
        name,
        "MinorGC" | "MajorGC" | "GCEvent" | "V8.GCScavenger" | "V8.GCCompactor"
    ) || name.starts_with("V8.GC")
        || name.starts_with("CppGC.")
        || name.starts_with("BlinkGC.")
        || name.starts_with("V8.Heap")
}

/// Category of a trace event by name. Unknown events are System, as in
/// DevTools (whose default "other" category is titled "System").
pub fn category_of(name: &str) -> TraceCategory {
    use TraceCategory::*;
    if is_gc(name) {
        return GC;
    }
    match name {
        "RunTask"
        | "Program"
        | "CpuProfiler::StartProfiling"
        | "v8.parseOnBackground"
        | "V8.FinalizeDeserialization" => System,
        "v8.parseOnBackgroundWaiting" => Idle,
        "GPUTask" => GPU,
        "AsyncTask"
        | "LayoutShift"
        | "SyntheticLayoutShift"
        | "SyntheticLayoutShiftCluster"
        | "EventTiming"
        | "HandlePostMessage"
        | "SchedulePostMessage" => Other,
        "ParseHTML"
        | "ParseAuthorStyleSheet"
        | "FrameStartedLoading"
        | "SoftNavigationStart"
        | "ResourceWillSendRequest"
        | "ResourceSendRequest"
        | "ResourceReceiveResponse"
        | "ResourceFinish"
        | "ResourceReceivedData" => Loading,
        "Animation"
        | "RequestMainThreadFrame"
        | "BeginFrame"
        | "BeginMainThreadFrame"
        | "DrawFrame"
        | "HitTest"
        | "ScheduleStyleRecalculation"
        | "UpdateLayoutTree"
        | "InvalidateLayout"
        | "Layerize"
        | "Layout"
        | "UpdateLayerTree"
        | "PrePaint"
        | "ScrollLayer"
        | "ComputeIntersections"
        | "firstContentfulPaint"
        | "SyntheticSoftFirstContentfulPaint"
        | "largestContentfulPaint::Candidate"
        | "largestContentfulPaint::CandidateForSoftNavigation" => Rendering,
        "PaintSetup" | "PaintImage" | "UpdateLayer" | "Paint" | "RasterTask" | "Commit"
        | "CompositeLayers" | "firstPaint" | "Decode Image" => Painting,
        "ProfileCall"
        | "JSSample"
        | "EventDispatch"
        | "TimerInstall"
        | "TimerRemove"
        | "TimerFire"
        | "XHRReadyStateChange"
        | "XHRLoad"
        | "v8.compile"
        | "v8.produceCache"
        | "V8.CompileCode"
        | "V8.OptimizeCode"
        | "EvaluateScript"
        | "V8.CompileModule"
        | "v8.produceModuleCache"
        | "v8.evaluateModule"
        | "v8.parseOnBackgroundParsing"
        | "v8.deserializeOnBackground"
        | "v8.wasm.streamFromResponseCallback"
        | "v8.wasm.compiledModule"
        | "v8.wasm.cachedModule"
        | "v8.wasm.moduleCacheHit"
        | "v8.wasm.moduleCacheInvalid"
        | "MarkLoad"
        | "MarkDOMContent"
        | "TimeStamp"
        | "ConsoleTime"
        | "UserTiming"
        | "RunMicrotasks"
        | "FunctionCall"
        | "RequestAnimationFrame"
        | "CancelAnimationFrame"
        | "FireAnimationFrame"
        | "RequestIdleCallback"
        | "CancelIdleCallback"
        | "FireIdleCallback"
        | "WebSocketCreate"
        | "WebSocketSendHandshakeRequest"
        | "WebSocketReceiveHandshakeResponse"
        | "WebSocketDestroy"
        | "WebSocketSend"
        | "WebSocketReceive"
        | "EmbedderCallback"
        | "DoEncrypt"
        | "DoEncryptReply"
        | "DoDecrypt"
        | "DoDecryptReply"
        | "DoDigest"
        | "DoDigestReply"
        | "DoSign"
        | "DoSignReply"
        | "DoVerify"
        | "DoVerifyReply"
        | "SchedulePostTaskCallback"
        | "RunPostTaskCallback"
        | "AbortPostTaskCallback"
        | "V8Console::runTask" => Scripting,
        // Node.js: timers, immediates and async_hooks callbacks run JS.
        "RunTimers" | "CheckImmediate" | "RunAndClearNativeImmediates" | "RunInContext" => {
            Scripting
        }
        _ if name.ends_with("_CALLBACK") => Scripting,
        _ => System,
    }
}

/// DevTools `isJSInvocationEvent`: events under which JS frames from CPU
/// samples are attached.
pub fn is_js_invocation(name: &str) -> bool {
    matches!(
        name,
        "RunMicrotasks"
            | "FunctionCall"
            | "EvaluateScript"
            | "v8.evaluateModule"
            | "EventDispatch"
            | "V8.Execute"
            | "V8Console::runTask"
    ) || name.starts_with("v8")
        || name.starts_with("V8")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_follow_devtools() {
        assert_eq!(category_of("FunctionCall"), TraceCategory::Scripting);
        assert_eq!(category_of("Layout"), TraceCategory::Rendering);
        assert_eq!(category_of("Paint"), TraceCategory::Painting);
        assert_eq!(category_of("ParseHTML"), TraceCategory::Loading);
        assert_eq!(category_of("MinorGC"), TraceCategory::GC);
        assert_eq!(category_of("V8.GC_SCAVENGER"), TraceCategory::GC);
        assert_eq!(category_of("RunTask"), TraceCategory::System);
        assert_eq!(category_of("SomethingUnknown"), TraceCategory::System);
        assert!(is_js_invocation("v8.run"));
        assert!(is_js_invocation("FunctionCall"));
        assert!(!is_js_invocation("Layout"));
    }
}
