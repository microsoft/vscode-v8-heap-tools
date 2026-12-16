//! Typed serde structs for the raw CDP profile formats.
//!
//! Strings borrow from the input where possible; large arrays deserialize
//! straight into typed vectors (no intermediate `serde_json::Value`).

use std::borrow::Cow;

use serde::{de, Deserialize, Deserializer};

use crate::Error;

/// `Runtime.CallFrame`.
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawCallFrame<'a> {
    #[serde(default, borrow)]
    pub function_name: Cow<'a, str>,
    #[serde(default, borrow, deserialize_with = "string_or_number")]
    pub script_id: Cow<'a, str>,
    #[serde(default, borrow)]
    pub url: Cow<'a, str>,
    #[serde(default = "minus_one")]
    pub line_number: i32,
    #[serde(default = "minus_one")]
    pub column_number: i32,
}

fn minus_one() -> i32 {
    -1
}

/// `scriptId` is a string in CDP, but some producers emit a number.
fn string_or_number<'de: 'a, 'a, D: Deserializer<'de>>(d: D) -> Result<Cow<'a, str>, D::Error> {
    struct V;
    impl<'de> de::Visitor<'de> for V {
        type Value = Cow<'de, str>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a string or number")
        }
        fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            Ok(Cow::Borrowed(v))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_string()))
        }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_string()))
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_string()))
        }
        fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_string()))
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(Cow::Borrowed(""))
        }
    }
    d.deserialize_any(V)
}

/// `Profiler.PositionTickInfo`. `line` is 1-based.
#[derive(Deserialize, Debug)]
struct RawPositionTick {
    #[serde(default)]
    ticks: f64,
}

/// `Profiler.ProfileNode`s, stored column-wise. Deserialized with seeds so
/// that `children` and `positionTicks` don't allocate per node.
#[derive(Debug, Default)]
pub(crate) struct RawNodes<'a> {
    pub id: Vec<i64>,
    pub call_frame: Vec<RawCallFrame<'a>>,
    pub hit_count: Vec<f64>,
    /// `children[children_offsets[i]..children_offsets[i + 1]]` are node i's children ids.
    pub children_offsets: Vec<u32>,
    pub children: Vec<i64>,
    pub parent: Vec<Option<i64>>,
    /// Sum of `positionTicks[].ticks`.
    pub ticks: Vec<f64>,
    /// Index into `$vscode.locations`, added by js-debug.
    pub location_id: Vec<Option<i64>>,
}

impl RawNodes<'_> {
    pub fn len(&self) -> usize {
        self.id.len()
    }

    pub fn children_of(&self, i: usize) -> &[i64] {
        &self.children[self.children_offsets[i] as usize..self.children_offsets[i + 1] as usize]
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for RawNodes<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> de::Visitor<'de> for V<'a> {
            type Value = RawNodes<'a>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an array of profile nodes")
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = RawNodes {
                    children_offsets: vec![0],
                    ..Default::default()
                };
                while seq.next_element_seed(NodeSeed(&mut out))?.is_some() {}
                Ok(out)
            }
        }
        d.deserialize_seq(V(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "camelCase")]
enum NodeField {
    Id,
    CallFrame,
    HitCount,
    Children,
    Parent,
    PositionTicks,
    LocationId,
    #[serde(other)]
    Other,
}

struct NodeSeed<'x, 'a>(&'x mut RawNodes<'a>);

impl<'de: 'a, 'a> de::DeserializeSeed<'de> for NodeSeed<'_, 'a> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de: 'a, 'a> de::Visitor<'de> for NodeSeed<'_, 'a> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a profile node")
    }
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let out = self.0;
        let (mut id, mut call_frame, mut hit_count, mut parent, mut ticks, mut location_id) =
            (None, None, None, None, 0.0, None);
        while let Some(key) = map.next_key::<NodeField>()? {
            match key {
                NodeField::Id => id = Some(map.next_value::<i64>()?),
                NodeField::CallFrame => call_frame = Some(map.next_value::<RawCallFrame<'de>>()?),
                NodeField::HitCount => hit_count = map.next_value::<Option<f64>>()?,
                NodeField::Children => map.next_value_seed(IdsSeed(&mut out.children))?,
                NodeField::Parent => parent = map.next_value::<Option<i64>>()?,
                NodeField::PositionTicks => ticks = map.next_value_seed(TicksSeed)?,
                NodeField::LocationId => location_id = map.next_value::<Option<i64>>()?,
                NodeField::Other => {
                    map.next_value::<de::IgnoredAny>()?;
                }
            }
        }
        out.id
            .push(id.ok_or_else(|| de::Error::missing_field("id"))?);
        out.call_frame
            .push(call_frame.ok_or_else(|| de::Error::missing_field("callFrame"))?);
        out.hit_count.push(hit_count.unwrap_or(0.0));
        out.parent.push(parent);
        out.ticks.push(ticks);
        out.location_id.push(location_id);
        out.children_offsets.push(out.children.len() as u32);
        Ok(())
    }
}

/// Appends an array of ids (or nothing for `null`) to a shared vector.
struct IdsSeed<'x>(&'x mut Vec<i64>);

impl<'de> de::DeserializeSeed<'de> for IdsSeed<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> de::Visitor<'de> for IdsSeed<'_> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("an array of node ids")
    }
    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while let Some(id) = seq.next_element::<i64>()? {
            self.0.push(id);
        }
        Ok(())
    }
}

/// Sums `positionTicks[].ticks` without allocating.
struct TicksSeed;

impl<'de> de::DeserializeSeed<'de> for TicksSeed {
    type Value = f64;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<f64, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> de::Visitor<'de> for TicksSeed {
    type Value = f64;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("an array of position ticks")
    }
    fn visit_unit<E: de::Error>(self) -> Result<f64, E> {
        Ok(0.0)
    }
    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<f64, A::Error> {
        let mut sum = 0.0;
        while let Some(t) = seq.next_element::<RawPositionTick>()? {
            sum += t.ticks;
        }
        Ok(sum)
    }
}

/// `Profiler.Profile`.
#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawCpuProfile<'a> {
    #[serde(borrow)]
    pub nodes: RawNodes<'a>,
    #[serde(default)]
    pub start_time: f64,
    #[serde(default)]
    pub end_time: f64,
    #[serde(default)]
    pub samples: Option<Vec<i64>>,
    #[serde(default)]
    pub time_deltas: Option<Vec<f64>>,
    #[serde(default, rename = "$vscode")]
    pub vscode: Option<RawVscode<'a>>,
}

/// `HeapProfiler.SamplingHeapProfileNode`.
#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawHeapNode<'a> {
    #[serde(borrow)]
    pub call_frame: RawCallFrame<'a>,
    #[serde(default)]
    pub self_size: f64,
    #[allow(dead_code)]
    #[serde(default)]
    pub id: i64,
    #[serde(default, borrow)]
    pub children: Vec<RawHeapNode<'a>>,
    #[serde(default)]
    pub location_id: Option<i64>,
}

/// `HeapProfiler.SamplingHeapProfileSample`.
#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawHeapSample {
    #[allow(dead_code)]
    #[serde(default)]
    pub size: f64,
    #[allow(dead_code)]
    #[serde(default)]
    pub node_id: i64,
}

/// `HeapProfiler.SamplingHeapProfile`.
#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawHeapProfile<'a> {
    #[serde(borrow)]
    pub head: RawHeapNode<'a>,
    #[serde(default)]
    pub samples: Vec<RawHeapSample>,
    #[serde(default, rename = "$vscode")]
    pub vscode: Option<RawVscode<'a>>,
}

/// The `$vscode` annotations added by js-debug.
#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawVscode<'a> {
    #[serde(default)]
    pub root_path: Option<String>,
    #[serde(default, borrow)]
    pub locations: Vec<RawAnnotationLocation<'a>>,
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawAnnotationLocation<'a> {
    #[serde(borrow)]
    pub call_frame: RawCallFrame<'a>,
    #[serde(default)]
    pub locations: Vec<RawSourceLocation>,
}

/// A DAP source location. Line and column are 1-based.
#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawSourceLocation {
    #[serde(default)]
    pub line_number: f64,
    #[serde(default)]
    pub column_number: f64,
    #[serde(default)]
    pub source: RawSource,
}

#[derive(Deserialize, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawSource {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub source_reference: Option<f64>,
}

fn from_slice<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> Result<T, Error> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    // Heap profile trees nest two JSON levels per stack frame; serde_json's
    // default limit of 128 would reject stacks deeper than ~64 frames.
    de.disable_recursion_limit();
    let value = T::deserialize(&mut de).map_err(|e| Error::Parse(e.to_string()))?;
    de.end().map_err(|e| Error::Parse(e.to_string()))?;
    Ok(value)
}

pub(crate) fn parse_cpu_profile(bytes: &[u8]) -> Result<RawCpuProfile<'_>, Error> {
    from_slice(bytes)
}

pub(crate) fn parse_heap_profile(bytes: &[u8]) -> Result<RawHeapProfile<'_>, Error> {
    from_slice(bytes)
}
