//! Summary statistics and gate verdict classification.

#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Faster,
    Slower,
    Inconclusive,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Faster => "faster",
            Self::Slower => "slower",
            Self::Inconclusive => "inconclusive",
        }
    }
}

pub fn median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "median requires at least one value");
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) * 0.5
    }
}

pub fn min_max(values: &[f64]) -> (f64, f64) {
    assert!(!values.is_empty(), "min_max requires at least one value");
    let mut lo = values[0];
    let mut hi = values[0];
    for &v in &values[1..] {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

/// Classifies `ours_ms` against `theirs_ms` using the 5% non-overlapping spread rule.
pub fn classify(ours_ms: &[f64], theirs_ms: &[f64]) -> Verdict {
    if ours_ms.len() < 3 || theirs_ms.len() < 3 {
        return Verdict::Inconclusive;
    }
    let (ours_min, ours_max) = min_max(ours_ms);
    let (theirs_min, theirs_max) = min_max(theirs_ms);
    if theirs_min > ours_max * 1.05 {
        Verdict::Faster
    } else if ours_min > theirs_max * 1.05 {
        Verdict::Slower
    } else {
        Verdict::Inconclusive
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_spread_and_computes_median() {
        assert_eq!(
            classify(&[1.0, 1.1, 1.05], &[2.0, 2.1, 2.05]),
            Verdict::Faster
        );
        assert_eq!(
            classify(&[2.0, 2.1, 2.05], &[1.0, 1.1, 1.05]),
            Verdict::Slower
        );
        assert_eq!(classify(&[1.0; 3], &[1.04; 3]), Verdict::Inconclusive);
        assert_eq!(classify(&[1.0; 3], &[1.06; 3]), Verdict::Faster);
        assert_eq!(classify(&[1.0; 2], &[2.0; 2]), Verdict::Inconclusive);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    }
}
