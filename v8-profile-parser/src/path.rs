//! Path helpers ported from vscode-js-profile-core (`path.ts`,
//! `profileAnnotations.ts`).

/// Converts a `file:///` URL to an absolute path; other strings are returned
/// unchanged. Windows drive letters are lowercased, as VS Code does.
pub fn maybe_file_url_to_path(url: &str) -> String {
    let Some(rest) = url.strip_prefix("file:///") else {
        return url.to_string();
    };
    let mut path = percent_decode(rest);
    if !path.starts_with('/') && !is_windows_path(&path) {
        path.insert(0, '/');
    }
    if is_windows_path(&path) {
        path[..1].make_ascii_lowercase();
    }
    path
}

/// Whether the path starts with a drive letter, e.g. `c:`.
pub fn is_windows_path(path: &str) -> bool {
    let b = path.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

/// Like `decodeURIComponent`, but leaves invalid sequences as they are
/// instead of throwing.
fn percent_decode(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = |c: u8| (c as char).to_digit(16);
            if let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

/// Last path segment of a path or URL (`/[^/\\]+$/`), or the whole string if
/// it ends with a separator.
pub fn basename(path_or_url: &str) -> &str {
    match path_or_url.rfind(['/', '\\']) {
        Some(i) if i + 1 < path_or_url.len() => &path_or_url[i + 1..],
        _ => path_or_url,
    }
}

fn is_win32_absolute(p: &str) -> bool {
    let b = p.as_bytes();
    (is_windows_path(p) && b.len() >= 3 && (b[2] == b'\\' || b[2] == b'/'))
        || p.starts_with('\\')
        || p.starts_with('/')
}

fn normalize_segments<'a>(p: &'a str, separators: &[char]) -> Vec<&'a str> {
    let mut out: Vec<&str> = Vec::new();
    for seg in p.split(separators) {
        match seg {
            "" | "." => {}
            ".." => {
                if matches!(out.last(), Some(s) if *s != "..") {
                    out.pop();
                } else {
                    out.push("..");
                }
            }
            s => out.push(s),
        }
    }
    out
}

fn relative_segments(
    from: &[&str],
    to: &[&str],
    eq: impl Fn(&str, &str) -> bool,
    sep: &str,
) -> String {
    let common = from.iter().zip(to).take_while(|(a, b)| eq(a, b)).count();
    let mut parts: Vec<&str> = vec![".."; from.len() - common];
    parts.extend_from_slice(&to[common..]);
    parts.join(sep)
}

/// Port of `properRelative`: `path.posix.relative` when `from` is a posix
/// absolute path, `path.win32.relative` when it is a Windows absolute path,
/// and a posix-style relative computation otherwise (both paths are then
/// treated as relative to the same working directory).
pub fn proper_relative(from: &str, to: &str) -> String {
    if from.starts_with('/') {
        let f = normalize_segments(from, &['/']);
        let t = normalize_segments(to, &['/']);
        relative_segments(&f, &t, |a, b| a == b, "/")
    } else if is_win32_absolute(from) {
        let f = normalize_segments(from, &['/', '\\']);
        let t = normalize_segments(to, &['/', '\\']);
        let same_root = match (f.first(), t.first()) {
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
            _ => false,
        };
        if is_windows_path(from) && !same_root {
            // different drives: node returns the resolved target path
            return t.join("\\");
        }
        relative_segments(&f, &t, |a, b| a.to_lowercase() == b.to_lowercase(), "\\")
    } else {
        let f = normalize_segments(from, &['/']);
        let t = normalize_segments(to, &['/']);
        relative_segments(&f, &t, |a, b| a == b, "/")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_urls() {
        assert_eq!(
            maybe_file_url_to_path("file:///C:/foo%20bar/a.js"),
            "c:/foo bar/a.js"
        );
        assert_eq!(maybe_file_url_to_path("file:///home/a.js"), "/home/a.js");
        assert_eq!(maybe_file_url_to_path("node:internal/x"), "node:internal/x");
        assert_eq!(maybe_file_url_to_path("file:///bad%zz"), "/bad%zz");
    }

    #[test]
    fn basenames() {
        assert_eq!(basename("file:///a/b/c.js"), "c.js");
        assert_eq!(basename("c:\\a\\b.ts"), "b.ts");
        assert_eq!(basename("plain"), "plain");
        assert_eq!(basename("a/"), "a/");
    }

    #[test]
    fn relative() {
        assert_eq!(proper_relative("/a/b", "/a/b/c/d.js"), "c/d.js");
        assert_eq!(proper_relative("/a/b", "/a/x.js"), "../x.js");
        assert_eq!(proper_relative("/a/b", "/a/b"), "");
        assert_eq!(
            proper_relative("C:\\Work", "c:\\work\\src\\a.ts"),
            "src\\a.ts"
        );
        assert_eq!(proper_relative("C:\\Work", "d:\\x.ts"), "d:\\x.ts");
        assert_eq!(proper_relative(".", "test.js"), "test.js");
    }
}
