//! JSON numbers retain the distinction between integers and binary64 values.
//! Use strings for wider integers, exact decimal or fractional values, and infinities.

use num_bigint::BigInt;
use num_rational::BigRational;
use serde::{Deserialize, Serialize, Serializer};
use std::{cmp::Ordering, fmt, str::FromStr};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Bound {
    NegativeInfinity,
    Finite(BigRational),
    PositiveInfinity,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
enum Input {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Text(String),
}

/// A totally ordered interval endpoint or query value. NaN is rejected.
///
/// `"0.1"` and `"1/10"` are equal, but the binary64 value `0.1` is slightly larger.
/// Keeping the input lets a serialized rule preserve its original number type.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "Input")]
pub struct Numeric {
    bound: Bound,
    input: Input,
}

impl Serialize for Numeric {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.input.serialize(serializer)
    }
}

impl PartialEq for Numeric {
    fn eq(&self, other: &Self) -> bool {
        self.bound == other.bound
    }
}

impl Eq for Numeric {}

impl PartialOrd for Numeric {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Numeric {
    fn cmp(&self, other: &Self) -> Ordering {
        self.bound.cmp(&other.bound)
    }
}

impl From<u64> for Numeric {
    fn from(n: u64) -> Self {
        Self {
            bound: Bound::Finite(BigRational::from_integer(n.into())),
            input: Input::Unsigned(n),
        }
    }
}

impl From<i64> for Numeric {
    fn from(n: i64) -> Self {
        Self {
            bound: Bound::Finite(BigRational::from_integer(n.into())),
            input: Input::Signed(n),
        }
    }
}

impl From<i32> for Numeric {
    fn from(n: i32) -> Self {
        Self::from(i64::from(n))
    }
}

impl TryFrom<f64> for Numeric {
    type Error = String;

    fn try_from(n: f64) -> Result<Self, Self::Error> {
        if n.is_infinite() {
            return n.to_string().parse();
        }
        let value = BigRational::from_float(n).ok_or("NaN cannot be ordered")?;
        Ok(Self {
            bound: Bound::Finite(value),
            input: Input::Float(n),
        })
    }
}

impl FromStr for Numeric {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_from(Input::Text(s.into()))
    }
}

impl TryFrom<Input> for Numeric {
    type Error = String;

    fn try_from(input: Input) -> Result<Self, Self::Error> {
        match input {
            Input::Unsigned(n) => Ok(Self::from(n)),
            Input::Signed(n) => Ok(Self::from(n)),
            Input::Float(n) => Self::try_from(n),
            Input::Text(ref s) => Ok(Self {
                bound: parse_bound(s)?,
                input,
            }),
        }
    }
}

// The exponent and the literal are bounded independently, so a tiny string
// such as "1e2147483647" cannot demand a multi-gigabyte allocation.
fn parse_bound(s: &str) -> Result<Bound, String> {
    if s.len() > 4096 {
        return Err("numeric literal exceeds 4096 bytes".into());
    }
    match s.to_ascii_lowercase().as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => return Ok(Bound::PositiveInfinity),
        "-inf" | "-infinity" => return Ok(Bound::NegativeInfinity),
        _ => {}
    }
    if let Some((n, d)) = s.split_once('/') {
        let numerator = integer(n)?;
        let denominator = integer(d)?;
        if denominator == BigInt::from(0) {
            return Err("fraction denominator must be nonzero".into());
        }
        return Ok(Bound::Finite(BigRational::new(numerator, denominator)));
    }
    let (mantissa, exponent) = match s.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().map_err(|_| "invalid decimal exponent")?),
        None => (s, 0),
    };
    if exponent.unsigned_abs() > 4096 {
        return Err("absolute decimal exponent exceeds 4096".into());
    }
    let (whole, decimal) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if !decimal.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid decimal digits".into());
    }
    let digits = integer(&format!("{whole}{decimal}"))?;
    let shift = exponent - decimal.len() as i32;
    let factor = BigInt::from(10).pow(shift.unsigned_abs());
    if shift < 0 {
        return Ok(Bound::Finite(BigRational::new(digits, factor)));
    }
    Ok(Bound::Finite(BigRational::from_integer(digits * factor)))
}

fn integer(s: &str) -> Result<BigInt, String> {
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err("expected a signed decimal integer".into());
    }
    s.parse().map_err(|e| format!("invalid integer: {e}"))
}

impl fmt::Display for Numeric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Python reasons preserve decimal points on integral floats and
        // always include the exponent sign and at least two exponent digits.
        if let Input::Float(value) = self.input {
            let raw = format!("{value:?}");
            if let Some((m, e)) = raw.split_once('e') {
                let exponent: i32 = e.parse().map_err(|_| fmt::Error)?;
                return write!(f, "{m}e{exponent:+03}");
            }
            return f.write_str(&raw);
        }
        match &self.bound {
            Bound::NegativeInfinity => f.write_str("-inf"),
            Bound::Finite(q) => write!(f, "{q}"),
            Bound::PositiveInfinity => f.write_str("inf"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_values_round_trip_including_binary64_endpoints() {
        let values: Vec<Numeric> = serde_json::from_str(
            r#"["-Infinity", -5, 1e-5, ".100", "1e-1", "+1/10", 0.1, 1.0, 9007199254740992, 9007199254740993, 18446744073709551615, "18446744073709551616", "inf"]"#,
        ).unwrap();
        assert!(values.is_sorted());
        assert_eq!(values[3], values[4]);
        assert_eq!(values[4], values[5]);
        assert!(values[5] < values[6]);
        assert!(values[8] < values[9]);
        assert!(values[10] < values[11]);
        assert_eq!(values[2].to_string(), "1e-05");
        assert_eq!(values[3].to_string(), "1/10");
        assert_eq!(values[7].to_string(), "1.0");
        assert_eq!(Numeric::try_from(1e16).unwrap().to_string(), "1e+16");
        assert_eq!(Numeric::try_from(f64::INFINITY).unwrap(), values[12]);
        let wire = serde_json::to_string(&values).unwrap();
        let decoded: Vec<Numeric> = serde_json::from_str(&wire).unwrap();
        assert_eq!(decoded, values);
    }

    #[test]
    fn reject_invalid_inputs_and_unbounded_exponents() {
        for invalid in [
            "",
            ".",
            "-.",
            "1_0",
            "1//3",
            "1/0",
            "0.1/2",
            "NaN",
            "1e-2147483648",
            "1e1000000000",
            ".-5",
        ] {
            assert!(invalid.parse::<Numeric>().is_err(), "{invalid:?}");
        }
        assert!(Numeric::try_from(f64::NAN).is_err());
        assert!(serde_json::from_str::<Numeric>("false").is_err());
        assert!(serde_json::from_str::<Numeric>("null").is_err());
    }
}
