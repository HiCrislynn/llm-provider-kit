//! Twin hosts: two addresses of one server, such as a CDN name and the
//! server's own name. A request whose host does not answer (no connection, a
//! dropped stream, the CDN's own error page) goes to the same path on the
//! other host, and the requests after it follow until the switch is old.
//!
//! The switch is process-wide: the main agent, its subagents, summaries and
//! titles all move together. It is kept per configured host, so a config on
//! one host and a config on its twin each have their own.

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

/// How long requests for a host stay on its twin after the host failed.
/// The host is tried again after that; failing again moves them back.
pub const RETURN_AFTER: Duration = Duration::from_secs(30 * 60);

/// Pairs of equivalent hosts, each `scheme://host[:port]` without a slash.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Twins {
    pairs: Vec<(String, String)>,
}

/// Configured host → when its requests moved to its twin.
fn switched() -> &'static Mutex<HashMap<String, Instant>> {
    static SWITCHED: OnceLock<Mutex<HashMap<String, Instant>>> = OnceLock::new();
    SWITCHED.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `url` without `host`, when `url` is on that host (not on a longer name
/// that starts the same).
fn path_on<'a>(url: &'a str, host: &str) -> Option<&'a str> {
    let rest = url.strip_prefix(host)?;
    (rest.is_empty() || rest.starts_with('/') || rest.starts_with('?')).then_some(rest)
}

impl Twins {
    pub fn new(pairs: &[(&str, &str)]) -> Self {
        Self {
            pairs: pairs
                .iter()
                .map(|(a, b)| {
                    (
                        a.trim_end_matches('/').to_string(),
                        b.trim_end_matches('/').to_string(),
                    )
                })
                .collect(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// The host `url` is on, its twin, and the rest of `url`.
    fn split<'a>(&self, url: &'a str) -> Option<(&str, &str, &'a str)> {
        self.pairs.iter().find_map(|(a, b)| {
            path_on(url, a)
                .map(|rest| (a.as_str(), b.as_str(), rest))
                .or_else(|| path_on(url, b).map(|rest| (b.as_str(), a.as_str(), rest)))
        })
    }

    /// The twin host of `url`'s host, when it has one.
    pub fn twin_of(&self, url: &str) -> Option<&str> {
        self.split(url).map(|(_, twin, _)| twin)
    }

    /// Where a request for `url` goes now: `url` itself, or the same path on
    /// its twin while `url`'s host is switched over.
    pub fn route(&self, url: &str) -> String {
        let Some((host, twin, rest)) = self.split(url) else {
            return url.to_string();
        };
        let mut switched = switched().lock().unwrap_or_else(|e| e.into_inner());
        match switched.get(host) {
            Some(since) if since.elapsed() < RETURN_AFTER => format!("{twin}{rest}"),
            Some(_) => {
                switched.remove(host);
                url.to_string()
            }
            None => url.to_string(),
        }
    }

    /// `used` (what [`Twins::route`] gave for `url`) failed at its host: the
    /// requests for `url` move to the other host. Answers the URL to try
    /// next, or None when `url` has no twin.
    pub fn fail(&self, url: &str, used: &str) -> Option<String> {
        let (host, twin, rest) = self.split(url)?;
        let mut switched = switched().lock().unwrap_or_else(|e| e.into_inner());
        if path_on(used, host).is_some() {
            switched.insert(host.to_string(), Instant::now());
            Some(format!("{twin}{rest}"))
        } else {
            switched.remove(host);
            Some(format!("{host}{rest}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_host_sends_its_requests_to_the_twin_until_the_twin_fails() {
        let twins = Twins::new(&[("https://www.twins-a.test", "https://api.twins-a.test/")]);
        let url = "https://www.twins-a.test/v1/responses";
        assert_eq!(twins.route(url), url);
        assert_eq!(
            twins.fail(url, url).as_deref(),
            Some("https://api.twins-a.test/v1/responses")
        );
        // Sticky: the next requests go to the twin, other paths too.
        assert_eq!(twins.route(url), "https://api.twins-a.test/v1/responses");
        assert_eq!(
            twins.route("https://www.twins-a.test/v1/messages"),
            "https://api.twins-a.test/v1/messages"
        );
        // The twin failing moves them back.
        assert_eq!(
            twins
                .fail(url, "https://api.twins-a.test/v1/responses")
                .as_deref(),
            Some(url)
        );
        assert_eq!(twins.route(url), url);
    }

    #[test]
    fn either_host_can_be_the_configured_one_and_each_switches_on_its_own() {
        let twins = Twins::new(&[("https://www.twins-b.test", "https://api.twins-b.test")]);
        let on_api = "https://api.twins-b.test/v1/chat/completions";
        assert_eq!(
            twins.fail(on_api, on_api).as_deref(),
            Some("https://www.twins-b.test/v1/chat/completions")
        );
        assert_eq!(
            twins.route(on_api),
            "https://www.twins-b.test/v1/chat/completions"
        );
        // A config on www is not moved by api's switch.
        let on_www = "https://www.twins-b.test/v1/models";
        assert_eq!(twins.route(on_www), on_www);
    }

    #[test]
    fn other_hosts_and_longer_names_are_left_alone() {
        let twins = Twins::new(&[("https://www.twins-c.test", "https://api.twins-c.test")]);
        for url in [
            "https://www.twins-c.test.evil.example/v1",
            "https://www.twins-c.testing/v1",
            "https://api.openai.com/v1/responses",
        ] {
            assert_eq!(twins.route(url), url);
            assert_eq!(twins.fail(url, url), None);
        }
        assert_eq!(
            twins.twin_of("https://www.twins-c.test"),
            Some("https://api.twins-c.test")
        );
        assert!(Twins::default().is_empty());
    }

    #[test]
    fn an_old_switch_tries_the_configured_host_again() {
        let twins = Twins::new(&[("https://www.twins-d.test", "https://api.twins-d.test")]);
        let url = "https://www.twins-d.test/v1/responses";
        // A clock that started less than RETURN_AFTER ago has no such past.
        let Some(old) = Instant::now().checked_sub(RETURN_AFTER + Duration::from_secs(1)) else {
            return;
        };
        switched()
            .lock()
            .unwrap()
            .insert("https://www.twins-d.test".to_string(), old);
        assert_eq!(twins.route(url), url);
        assert!(!switched()
            .lock()
            .unwrap()
            .contains_key("https://www.twins-d.test"));
    }
}
