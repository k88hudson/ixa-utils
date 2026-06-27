//! Wire-format tests: every `RateSpec` variant roundtrips, and the tag/field
//! casing is the stable `"type"`-tagged, camelCase wire format.

use ixa_rates::{ParametricDist, RateSpec};

#[test]
fn constant_without_support_end_is_unbounded() {
    let spec: RateSpec = serde_json::from_str(r#"{"type":"constant","value":0.5}"#).unwrap();
    match spec {
        RateSpec::Constant { value, support_end } => {
            assert_eq!(value, 0.5);
            assert_eq!(support_end, None);
        }
        _ => panic!("wrong variant"),
    }
}

#[test]
fn constant_with_support_end_camel_case() {
    let spec: RateSpec =
        serde_json::from_str(r#"{"type":"constant","value":0.5,"supportEnd":10.0}"#).unwrap();
    match spec {
        RateSpec::Constant { support_end, .. } => assert_eq!(support_end, Some(10.0)),
        _ => panic!("wrong variant"),
    }
}

#[test]
fn empirical_default_scale_is_one() {
    let spec: RateSpec =
        serde_json::from_str(r#"{"type":"empirical","points":[[0.0,0.5],[10.0,0.5]]}"#).unwrap();
    match spec {
        RateSpec::Empirical { scale, .. } => assert_eq!(scale, 1.0),
        _ => panic!("wrong variant"),
    }
}

#[test]
fn empirical_roundtrip() {
    let spec = RateSpec::Empirical {
        points: vec![[0.0, 0.5], [20.0, 0.1]],
        scale: 1.0,
    };
    let json = serde_json::to_string(&spec).unwrap();
    assert!(json.contains("\"type\":\"empirical\""));
    assert_eq!(serde_json::from_str::<RateSpec>(&json).unwrap(), spec);
}

#[test]
fn constant_roundtrip_wire_shape() {
    let spec = RateSpec::Constant {
        value: 0.42,
        support_end: Some(3.0),
    };
    let json = serde_json::to_string(&spec).unwrap();
    assert!(json.contains("\"type\":\"constant\""));
    assert!(json.contains("\"supportEnd\":3.0"));
    assert_eq!(serde_json::from_str::<RateSpec>(&json).unwrap(), spec);
}

#[test]
fn parametric_roundtrip_dist_tag() {
    let spec = RateSpec::Parametric {
        dist: ParametricDist::Weibull {
            shape: 2.0,
            scale: 3.0,
        },
        scale: 1.0,
    };
    let json = serde_json::to_string(&spec).unwrap();
    assert!(json.contains("\"type\":\"parametric\""));
    assert!(json.contains("\"dist\":\"weibull\""));
    assert_eq!(serde_json::from_str::<RateSpec>(&json).unwrap(), spec);
}

#[test]
fn library_roundtrip() {
    let spec = RateSpec::Library {
        rates: vec![vec![[0.0, 1.0], [2.0, 1.0]], vec![[0.0, 1.0], [4.0, 0.5]]],
        scale: 2.0,
    };
    let json = serde_json::to_string(&spec).unwrap();
    assert!(json.contains("\"type\":\"library\""));
    assert_eq!(serde_json::from_str::<RateSpec>(&json).unwrap(), spec);
}
