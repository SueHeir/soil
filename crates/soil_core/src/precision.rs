//! Compile-time precision selection (`Real` and `Accum`).
//!
//! | feature            | [`Real`] | [`Accum`] | default |
//! |--------------------|----------|-----------|---------|
//! | `precision-double` | `f64`    | `f64`     | yes     |
//! | `precision-mixed`  | `f32`    | `f64`     | no      |
//! | `precision-single` | `f32`    | `f32`     | no      |

#[cfg(any(
    all(feature = "precision-double", feature = "precision-mixed"),
    all(feature = "precision-double", feature = "precision-single"),
    all(feature = "precision-mixed", feature = "precision-single"),
))]
compile_error!(
    "exactly one of the `precision-double`, `precision-mixed`, `precision-single` \
     features may be enabled at a time"
);

#[cfg(not(any(
    feature = "precision-double",
    feature = "precision-mixed",
    feature = "precision-single"
)))]
compile_error!(
    "one of the `precision-double`, `precision-mixed`, `precision-single` features \
     must be enabled (the default feature set enables `precision-double`)"
);

/// Per-atom compute/storage scalar (`f64` in double, `f32` in mixed/single).
#[cfg(feature = "precision-double")]
pub type Real = f64;
/// Per-atom compute/storage scalar (`f64` in double, `f32` in mixed/single).
#[cfg(any(feature = "precision-mixed", feature = "precision-single"))]
pub type Real = f32;

/// Accumulation scalar for forces, energy, and virial (`f64` in double/mixed, `f32` in single).
#[cfg(any(feature = "precision-double", feature = "precision-mixed"))]
pub type Accum = f64;
/// Accumulation scalar for forces, energy, and virial (`f64` in double/mixed, `f32` in single).
#[cfg(feature = "precision-single")]
pub type Accum = f32;

#[inline]
pub(crate) fn real_to_f64(v: Real) -> f64 {
    #[cfg(feature = "precision-double")]
    {
        v
    }
    #[cfg(any(feature = "precision-mixed", feature = "precision-single"))]
    {
        v as f64
    }
}

#[inline]
pub(crate) fn accum_to_f64(v: Accum) -> f64 {
    #[cfg(any(feature = "precision-double", feature = "precision-mixed"))]
    {
        v
    }
    #[cfg(feature = "precision-single")]
    {
        v as f64
    }
}
