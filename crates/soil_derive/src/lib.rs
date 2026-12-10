//! Proc-macro crate providing `#[derive(AtomData)]`.
//!
//! Generates a `soil_core::AtomData` implementation for named-field structs whose
//! fields are `Vec<f64>` or `Vec<[f64; N]>`. Fields serialize in declaration order
//! (changing field order breaks migration/restart wire compatibility).
//!
//! Supported field attributes:
//! - `#[forward]`: overwrite ghosts from owner in `pack_forward` / `unpack_forward`
//! - `#[reverse]`: accumulate (`+=`) ghosts into owner in `pack_reverse` / `unpack_reverse`
//! - `#[zero]`: resize and zero-fill in `zero()`

#![warn(missing_docs)]

use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, DeriveInput, Fields, Type};

#[derive(Debug, PartialEq, Eq)]
enum FieldKind {
    Scalar,
    Array(usize),
}

fn classify_field(ty: &Type) -> Option<FieldKind> {
    let Type::Path(type_path) = ty else {
        return None;
    };
    let segments = &type_path.path.segments;
    if segments.len() != 1 || segments[0].ident != "Vec" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &segments[0].arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    let syn::GenericArgument::Type(inner) = &args.args[0] else {
        return None;
    };

    if let Type::Path(inner_path) = inner {
        if inner_path.path.is_ident("f64") {
            return Some(FieldKind::Scalar);
        }
    }

    if let Type::Array(arr) = inner {
        if let Type::Path(elem_path) = arr.elem.as_ref() {
            if elem_path.path.is_ident("f64") {
                if let syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Int(lit_int),
                    ..
                }) = &arr.len
                {
                    if let Ok(n) = lit_int.base10_parse::<usize>() {
                        return Some(FieldKind::Array(n));
                    }
                }
            }
        }
    }

    None
}

struct FieldAttrs {
    is_forward: bool,
    is_reverse: bool,
    is_zero: bool,
}

fn parse_field_attrs(field: &syn::Field) -> syn::Result<FieldAttrs> {
    let mut attrs = FieldAttrs {
        is_forward: false,
        is_reverse: false,
        is_zero: false,
    };
    for attr in &field.attrs {
        let flag = if attr.path().is_ident("forward") {
            Some(&mut attrs.is_forward)
        } else if attr.path().is_ident("reverse") {
            Some(&mut attrs.is_reverse)
        } else if attr.path().is_ident("zero") {
            Some(&mut attrs.is_zero)
        } else {
            None
        };
        if let Some(slot) = flag {
            attr.meta.require_path_only()?;
            *slot = true;
        }
    }
    Ok(attrs)
}

struct FieldInfo {
    ident: syn::Ident,
    kind: FieldKind,
    attrs: FieldAttrs,
}

/// Derives `soil_core::AtomData` for a named-field struct of `Vec<f64>` / `Vec<[f64; N]>` columns.
///
/// Emits a compile error if applied to non-structs, tuple/unit structs, generic structs,
/// fields with unsupported types, or `#[forward]`/`#[reverse]`/`#[zero]` with arguments.
#[proc_macro_derive(AtomData, attributes(forward, reverse, zero))]
pub fn derive_atom_data(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand_atom_data(&input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn expand_atom_data(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let name = &input.ident;

    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "AtomData cannot be derived for generic structs",
        ));
    }

    let fields = match &input.data {
        syn::Data::Struct(data) => match &data.fields {
            Fields::Named(named) => &named.named,
            other => {
                return Err(syn::Error::new_spanned(
                    other,
                    "AtomData can only be derived for structs with named fields \
                     (e.g. `struct Foo { field: Vec<f64> }`)",
                ));
            }
        },
        _ => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                "AtomData can only be derived for structs, not enums or unions",
            ));
        }
    };

    let mut field_infos = Vec::with_capacity(fields.len());
    for field in fields {
        let ident = field
            .ident
            .as_ref()
            .expect("named struct field has ident")
            .clone();
        let Some(kind) = classify_field(&field.ty) else {
            return Err(syn::Error::new_spanned(
                &field.ty,
                format!(
                    "AtomData: field `{ident}` has an unsupported type; \
                     expected `Vec<f64>` or `Vec<[f64; N]>`"
                ),
            ));
        };
        let attrs = parse_field_attrs(field)?;
        field_infos.push(FieldInfo { ident, kind, attrs });
    }

    let truncate_stmts: Vec<_> = field_infos
        .iter()
        .map(|f| {
            let id = &f.ident;
            quote! { self.#id.truncate(n); }
        })
        .collect();

    let swap_remove_stmts: Vec<_> = field_infos
        .iter()
        .map(|f| {
            let id = &f.ident;
            quote! { self.#id.swap_remove(i); }
        })
        .collect();

    let first_len = field_infos
        .first()
        .map(|f| {
            let id = &f.ident;
            quote! { self.#id.len() }
        })
        .unwrap_or_else(|| quote! { 0 });

    let default_stmts: Vec<_> = field_infos
        .iter()
        .map(|f| {
            let id = &f.ident;
            match f.kind {
                FieldKind::Scalar => quote! { self.#id.push(0.0); },
                FieldKind::Array(n) => quote! { self.#id.push([0.0; #n]); },
            }
        })
        .collect();

    let row_checks: Vec<_> = field_infos
        .iter()
        .map(|f| {
            let id = &f.ident;
            quote! {
                if self.#id.len() != expected {
                    return ::std::result::Result::Err(
                        ::soil_core::AtomDataRegistrationError::RowCountMismatch {
                            type_name: ::std::any::type_name::<Self>(),
                            expected,
                            actual: self.#id.len(),
                        },
                    );
                }
            }
        })
        .collect();

    let snapshot_fields: Vec<_> = field_infos
        .iter()
        .map(|f| {
            let id = &f.ident;
            quote! { #id: ::std::clone::Clone::clone(&self.#id) }
        })
        .collect();

    let pack_stmts: Vec<_> = field_infos
        .iter()
        .map(|f| {
            let id = &f.ident;
            match f.kind {
                FieldKind::Scalar => quote! { buf.push(self.#id[i]); },
                FieldKind::Array(_) => quote! { buf.extend_from_slice(&self.#id[i]); },
            }
        })
        .collect();

    let (unpack_stmts, total_size) = build_unpack_stmts(&field_infos);
    let unpack_guard = (total_size > 0).then(|| {
        quote! {
            ::std::assert!(
                buf.len() >= #total_size,
                "AtomData::unpack buffer too short: need {}, got {}",
                #total_size,
                buf.len(),
            );
        }
    });

    let perm_stmts: Vec<_> = field_infos
        .iter()
        .map(|f| {
            let id = &f.ident;
            quote! {
                ::soil_core::apply_permutation_in_place(&mut self.#id, perm, n, visited);
            }
        })
        .collect();

    let empty_silencers = field_infos.is_empty().then(|| {
        (
            quote! { let _ = expected; },
            quote! { let _ = n; },
            quote! { let _ = i; },
            quote! { let _ = (i, buf); },
            quote! { let _ = buf; },
            quote! { let _ = (perm, n, visited); },
        )
    });
    let (s_expected, s_n, s_i, s_pack, s_unpack, s_perm) = match empty_silencers {
        Some(t) => t,
        None => (
            quote! {},
            quote! {},
            quote! {},
            quote! {},
            quote! {},
            quote! {},
        ),
    };

    let forward_methods = build_comm_methods(&field_infos, CommDirection::Forward);
    let reverse_methods = build_comm_methods(&field_infos, CommDirection::Reverse);
    let zero_method = build_zero_method(&field_infos);

    Ok(quote! {
        impl ::soil_core::AtomData for #name {
            fn as_any(&self) -> &dyn ::std::any::Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn ::std::any::Any {
                self
            }

            fn snapshot(&self) -> ::std::boxed::Box<dyn ::soil_core::AtomData> {
                ::std::boxed::Box::new(Self { #(#snapshot_fields),* })
            }

            fn len(&self) -> usize {
                #first_len
            }

            unsafe fn push_default(&mut self) {
                #(#default_stmts)*
            }

            fn validate_rows(
                &self,
                expected: usize,
            ) -> ::std::result::Result<(), ::soil_core::AtomDataRegistrationError> {
                #s_expected
                #(#row_checks)*
                ::std::result::Result::Ok(())
            }

            unsafe fn truncate(&mut self, n: usize) {
                #s_n
                #(#truncate_stmts)*
            }

            unsafe fn swap_remove(&mut self, i: usize) {
                #s_i
                #(#swap_remove_stmts)*
            }

            fn pack(&self, i: usize, buf: &mut ::std::vec::Vec<f64>) {
                #s_pack
                #(#pack_stmts)*
            }

            unsafe fn unpack(&mut self, buf: &[f64]) -> usize {
                #s_unpack
                #unpack_guard
                #(#unpack_stmts)*
                #total_size
            }

            unsafe fn apply_permutation(&mut self, perm: &[usize], n: usize) {
                let mut visited = ::std::vec::Vec::new();
                // SAFETY: Caller upholds `apply_permutation`'s contract, which matches
                // `apply_permutation_with_scratch`.
                unsafe { self.apply_permutation_with_scratch(perm, n, &mut visited) };
            }

            unsafe fn apply_permutation_with_scratch(
                &mut self,
                perm: &[usize],
                n: usize,
                visited: &mut ::std::vec::Vec<bool>,
            ) {
                #s_perm
                #(#perm_stmts)*
            }

            #forward_methods
            #reverse_methods
            #zero_method
        }
    })
}

fn build_unpack_stmts(fields: &[FieldInfo]) -> (Vec<proc_macro2::TokenStream>, usize) {
    let mut stmts = Vec::with_capacity(fields.len());
    let mut offset: usize = 0;
    for f in fields {
        let id = &f.ident;
        match f.kind {
            FieldKind::Scalar => {
                stmts.push(quote! { self.#id.push(buf[#offset]); });
                offset += 1;
            }
            FieldKind::Array(n) => {
                let indices: Vec<_> = (0..n).map(|j| offset + j).collect();
                stmts.push(quote! { self.#id.push([#(buf[#indices]),*]); });
                offset += n;
            }
        }
    }
    (stmts, offset)
}

enum CommDirection {
    Forward,
    Reverse,
}

fn build_comm_methods(fields: &[FieldInfo], direction: CommDirection) -> proc_macro2::TokenStream {
    let is_forward = matches!(direction, CommDirection::Forward);
    let selected: Vec<_> = fields
        .iter()
        .filter(|f| {
            if is_forward {
                f.attrs.is_forward
            } else {
                f.attrs.is_reverse
            }
        })
        .collect();

    if selected.is_empty() {
        return quote! {};
    }

    let mut comm_size: usize = 0;
    let mut pack_stmts = Vec::with_capacity(selected.len());
    let mut unpack_stmts = Vec::with_capacity(selected.len());

    for f in &selected {
        let id = &f.ident;
        let off = comm_size;
        match f.kind {
            FieldKind::Scalar => {
                pack_stmts.push(quote! { buf.push(self.#id[i]); });
                if is_forward {
                    unpack_stmts.push(quote! { self.#id[i] = buf[#off]; });
                } else {
                    unpack_stmts.push(quote! { self.#id[i] += buf[#off]; });
                }
                comm_size += 1;
            }
            FieldKind::Array(n) => {
                pack_stmts.push(quote! { buf.extend_from_slice(&self.#id[i]); });
                if is_forward {
                    let indices: Vec<_> = (0..n).map(|j| off + j).collect();
                    unpack_stmts.push(quote! { self.#id[i] = [#(buf[#indices]),*]; });
                } else {
                    let elem_stmts: Vec<_> = (0..n)
                        .map(|j| {
                            let idx = off + j;
                            quote! { self.#id[i][#j] += buf[#idx]; }
                        })
                        .collect();
                    unpack_stmts.push(quote! { #(#elem_stmts)* });
                }
                comm_size += n;
            }
        }
    }

    let unpack_guard = (comm_size > 0).then(|| {
        quote! {
            ::std::assert!(
                buf.len() >= #comm_size,
                "AtomData comm unpack buffer too short: need {}, got {}",
                #comm_size,
                buf.len(),
            );
        }
    });

    if is_forward {
        quote! {
            fn pack_forward(&self, i: usize, buf: &mut ::std::vec::Vec<f64>) {
                #(#pack_stmts)*
            }
            fn unpack_forward(&mut self, i: usize, buf: &[f64]) -> usize {
                #unpack_guard
                #(#unpack_stmts)*
                #comm_size
            }
            fn forward_comm_size(&self) -> usize { #comm_size }
        }
    } else {
        quote! {
            fn pack_reverse(&self, i: usize, buf: &mut ::std::vec::Vec<f64>) {
                #(#pack_stmts)*
            }
            fn unpack_reverse(&mut self, i: usize, buf: &[f64]) -> usize {
                #unpack_guard
                #(#unpack_stmts)*
                #comm_size
            }
            fn reverse_comm_size(&self) -> usize { #comm_size }
        }
    }
}

fn build_zero_method(fields: &[FieldInfo]) -> proc_macro2::TokenStream {
    let zero_fields: Vec<_> = fields.iter().filter(|f| f.attrs.is_zero).collect();

    if zero_fields.is_empty() {
        return quote! {};
    }

    let zero_stmts: Vec<_> = zero_fields
        .iter()
        .map(|f| {
            let id = &f.ident;
            match f.kind {
                FieldKind::Scalar => quote! {
                    self.#id.resize(n, 0.0);
                    self.#id[..n].fill(0.0);
                },
                FieldKind::Array(n_lit) => quote! {
                    self.#id.resize(n, [0.0; #n_lit]);
                    self.#id[..n].fill([0.0; #n_lit]);
                },
            }
        })
        .collect();

    quote! {
        fn zero(&mut self, n: usize) {
            #(#zero_stmts)*
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_field_accepts_scalar_and_fixed_array() {
        let scalar: Type = syn::parse_quote!(Vec<f64>);
        assert_eq!(classify_field(&scalar), Some(FieldKind::Scalar));

        let vec3: Type = syn::parse_quote!(Vec<[f64; 3]>);
        assert_eq!(classify_field(&vec3), Some(FieldKind::Array(3)));
    }

    #[test]
    fn classify_field_rejects_unsupported_types() {
        let bad_types: [Type; 4] = [
            syn::parse_quote!(Vec<f32>),
            syn::parse_quote!(Vec<[f32; 3]>),
            syn::parse_quote!(f64),
            syn::parse_quote!(Option<Vec<f64>>),
        ];
        for ty in bad_types {
            assert_eq!(classify_field(&ty), None);
        }
    }

    #[test]
    fn expand_rejects_generics_and_malformed_attrs() {
        let generic: DeriveInput = syn::parse_quote! {
            struct Generic<T> { x: Vec<f64> }
        };
        assert!(expand_atom_data(&generic).is_err());

        let bad_attr: DeriveInput = syn::parse_quote! {
            struct BadAttr {
                #[forward(extra)]
                x: Vec<f64>,
            }
        };
        assert!(expand_atom_data(&bad_attr).is_err());
    }
}
