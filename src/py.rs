use std::collections::HashSet;

use pyo3::{
    IntoPyObjectExt, PyResult, exceptions,
    prelude::*,
    pybacked::PyBackedStr,
    types::{PyBytes, PyList},
};
use rustc_hash::FxHashMap as HashMap;

use crate::{CoreBPE, Rank, byte_pair_encode};

#[pymethods]
impl CoreBPE {
    #[new]
    fn py_new(
        encoder: HashMap<Vec<u8>, Rank>,
        special_tokens_encoder: HashMap<String, Rank>,
        pattern: &str,
    ) -> PyResult<Self> {
        Self::new_internal(encoder, special_tokens_encoder, pattern)
            .map_err(|e| PyErr::new::<exceptions::PyValueError, _>(e.to_string()))
    }

    // ====================
    // Encoding
    // ====================

    #[pyo3(name = "encode_ordinary")]
    fn py_encode_ordinary(&self, py: Python, text: &str) -> Vec<Rank> {
        py.detach(|| self.encode_ordinary(text))
    }

    #[pyo3(name = "encode")]
    fn py_encode(
        &self,
        py: Python,
        text: &str,
        allowed_special: HashSet<PyBackedStr>,
    ) -> PyResult<Vec<Rank>> {
        py.detach(|| {
            let allowed_special: HashSet<&str> =
                allowed_special.iter().map(|s| s.as_ref()).collect();
            match self.encode(text, &allowed_special) {
                Ok((tokens, _)) => Ok(tokens),
                Err(e) => Err(PyErr::new::<exceptions::PyValueError, _>(e.message)),
            }
        })
    }

    fn encode_to_tiktoken_buffer(
        &self,
        py: Python,
        text: &str,
        allowed_special: HashSet<PyBackedStr>,
    ) -> PyResult<Py<PyAny>> {
        let tokens_res = py.detach(|| {
            let allowed_special: HashSet<&str> =
                allowed_special.iter().map(|s| s.as_ref()).collect();
            self.encode(text, &allowed_special)
        });

        let tokens = match tokens_res {
            Ok((tokens, _)) => tokens,
            Err(e) => return Err(PyErr::new::<exceptions::PyValueError, _>(e.message)),
        };

        let buffer = TiktokenBuffer { tokens };
        buffer.into_py_any(py)
    }

    fn _encode_bytes(&self, py: Python, bytes: &[u8]) -> Vec<Rank> {
        py.detach(|| {
            match std::str::from_utf8(bytes) {
                // Straightforward case
                Ok(text) => self.encode_ordinary(text),
                // Oops, don't actually have UTF-8. But we need to do the regex splitting in
                // Unicode space, so we make our best guess at where we would have splits
                Err(e) => {
                    let text = unsafe { std::str::from_utf8_unchecked(&bytes[..e.valid_up_to()]) };
                    let (tokens, last_piece_token_len) =
                        self.encode(text, &HashSet::new()).unwrap();
                    let (mut tokens, last_piece_token_len) =
                        self._increase_last_piece_token_len(tokens, last_piece_token_len);

                    let mut unstable_bytes;
                    if !tokens.is_empty() && last_piece_token_len > 0 {
                        // Lop off the tokens from the last piece and run BPE on the remaining bytes
                        // This likely matches what models see better, e.g. if you assume we're
                        // dealing with truncated UTF-8 bytes.
                        // Niche, but note this may not be correct if we'd have had a regex
                        // split between the valid UTF-8 and the invalid bytes.
                        unstable_bytes = self
                            .decode_bytes(&tokens[tokens.len() - last_piece_token_len..])
                            .unwrap();
                        unstable_bytes.extend_from_slice(&bytes[e.valid_up_to()..]);

                        tokens.truncate(tokens.len() - last_piece_token_len);
                    } else {
                        unstable_bytes = bytes[e.valid_up_to()..].to_vec();
                    }

                    if !unstable_bytes.is_empty() {
                        match self.encoder.get(&unstable_bytes) {
                            Some(token) => tokens.push(*token),
                            None => {
                                tokens.extend(&byte_pair_encode(&unstable_bytes, &self.encoder))
                            }
                        }
                    }
                    tokens
                }
            }
        })
    }

    #[pyo3(name = "encode_with_unstable")]
    fn py_encode_with_unstable(
        &self,
        py: Python,
        text: &str,
        allowed_special: HashSet<PyBackedStr>,
    ) -> PyResult<(Vec<Rank>, Py<PyList>)> {
        let (tokens, completions): (Vec<Rank>, HashSet<Vec<Rank>>) = py.detach(|| {
            let allowed_special: HashSet<&str> =
                allowed_special.iter().map(|s| s.as_ref()).collect();
            self._encode_unstable_native(text, &allowed_special)
        });
        let py_completions = PyList::new(py, completions.into_iter())?;
        Ok((tokens, py_completions.into()))
    }

    fn encode_single_token(&self, piece: &[u8]) -> PyResult<Rank> {
        if let Some(token) = self.encoder.get(piece).copied() {
            return Ok(token);
        }
        if let Ok(piece_str) = std::str::from_utf8(piece) {
            if let Some(token) = self.special_tokens_encoder.get(piece_str).copied() {
                return Ok(token);
            }
        }
        Err(PyErr::new::<exceptions::PyKeyError, _>(piece.to_owned()))
    }

    fn encode_single_piece(&self, piece: &[u8]) -> Vec<Rank> {
        if let Some(token) = self.encoder.get(piece) {
            return vec![*token];
        }
        byte_pair_encode(piece, &self.encoder)
    }

    // ====================
    // Decoding
    // ====================

    #[pyo3(name = "decode_bytes")]
    fn py_decode_bytes(&self, py: Python, tokens: &Bound<'_, PyAny>) -> Result<Py<PyBytes>, PyErr> {
        // Fast path for the common case where `tokens` is a concrete `list`:
        // stream every token's bytes straight into the destination Python
        // `bytes` object in a single pass. The output object is allocated up
        // front with a generous estimate, appended to in place, and trimmed to
        // the exact length once the last token has been written, so the decode
        // needs no side buffer and no second traversal of the tokens.
        //
        // Note: unlike the non-`list` path, this holds the GIL for the whole
        // decode because it reads Python list items throughout. That is the
        // right trade single-threaded, but it does not release the GIL the way
        // `py.detach` does, so multi-threaded decoding on a GIL build won't
        // overlap here.
        if let Ok(list) = tokens.downcast::<PyList>() {
            // Vocabulary tokens are short (a handful of bytes), so eight bytes
            // per token covers real text without ever growing the buffer; the
            // grow path below keeps longer-than-expected input correct.
            let mut out = BytesBuf::with_capacity(py, list.len().saturating_mul(8).max(64))?;
            for item in list.iter() {
                let token = read_rank(&item)?;
                let token_bytes = self.token_bytes(token).ok_or_else(|| {
                    pyo3::exceptions::PyKeyError::new_err(format!(
                        "Invalid token for decoding: {token}"
                    ))
                })?;
                out.extend_from_slice(py, token_bytes)?;
            }
            return out.finish(py);
        }

        // Non-`list` inputs keep the original generic extraction path.
        let tokens: Vec<Rank> = tokens.extract()?;
        match py.detach(|| self.decode_bytes(&tokens)) {
            Ok(bytes) => Ok(PyBytes::new(py, &bytes).into()),
            Err(e) => Err(pyo3::exceptions::PyKeyError::new_err(format!("{}", e))),
        }
    }

    fn decode_single_token_bytes(&self, py: Python, token: Rank) -> PyResult<Py<PyBytes>> {
        if let Some(bytes) = self.decoder.get(&token) {
            return Ok(PyBytes::new(py, bytes).into());
        }
        if let Some(bytes) = self.special_tokens_decoder.get(&token) {
            return Ok(PyBytes::new(py, bytes).into());
        }
        Err(PyErr::new::<exceptions::PyKeyError, _>(token.to_string()))
    }

    // ====================
    // Miscellaneous
    // ====================

    fn token_byte_values(&self, py: Python) -> Vec<Py<PyBytes>> {
        self.sorted_token_bytes
            .iter()
            .map(|x| PyBytes::new(py, x).into())
            .collect()
    }
}

/// A Python `bytes` object being filled in place.
///
/// `decode_bytes` does not know the output length before it has resolved every
/// token, so the alternative is either a second traversal of the token list or
/// a side buffer that is copied into the final object. Instead this allocates
/// an over-sized `bytes` (uninitialised, so there is no zero-fill), appends to
/// it, and trims it to the exact length at the end — CPython's own idiom for
/// building `bytes` of unknown length.
struct BytesBuf {
    /// Owned reference to the `bytes` under construction, null once finished
    /// or after a failed resize (which frees the object).
    obj: *mut pyo3::ffi::PyObject,
    /// Cached `PyBytes_AS_STRING(obj)`, refreshed whenever `obj` is resized.
    data: *mut u8,
    len: usize,
    capacity: usize,
}

impl BytesBuf {
    fn with_capacity(py: Python<'_>, capacity: usize) -> PyResult<Self> {
        // SAFETY: a null data pointer asks CPython for an uninitialised buffer
        // of the given size, which is exactly what we want to fill ourselves.
        let obj = unsafe {
            pyo3::ffi::PyBytes_FromStringAndSize(
                std::ptr::null(),
                capacity as pyo3::ffi::Py_ssize_t,
            )
        };
        if obj.is_null() {
            return Err(Self::err(py));
        }
        // SAFETY: `obj` is a non-null `bytes` object we own.
        let data = unsafe { pyo3::ffi::PyBytes_AS_STRING(obj) } as *mut u8;
        Ok(Self {
            obj,
            data,
            len: 0,
            capacity,
        })
    }

    #[inline]
    fn extend_from_slice(&mut self, py: Python<'_>, bytes: &[u8]) -> PyResult<()> {
        let len = bytes.len();
        if self.len + len > self.capacity {
            self.grow(py, self.len + len)?;
        }
        // SAFETY: `data` points at `capacity` writable bytes, and the check
        // above guarantees `len` more of them are available at `self.len`.
        unsafe {
            let src = bytes.as_ptr();
            let dst = self.data.add(self.len);
            // Vocabulary tokens are overwhelmingly a few bytes long, where a
            // `memcpy` call costs more than the copy itself. Emit those as one
            // or two fixed-width loads/stores (still reading only the token's
            // own bytes) and keep `memcpy` for the rare long token.
            match len {
                0 => {}
                1 => *dst = *src,
                2..=3 => {
                    // 2..=3 bytes: two overlapping 2-byte moves.
                    let a = std::ptr::read_unaligned(src as *const u16);
                    let b = std::ptr::read_unaligned(src.add(len - 2) as *const u16);
                    std::ptr::write_unaligned(dst as *mut u16, a);
                    std::ptr::write_unaligned(dst.add(len - 2) as *mut u16, b);
                }
                4..=8 => {
                    // 4..=8 bytes: two overlapping 4-byte moves.
                    let a = std::ptr::read_unaligned(src as *const u32);
                    let b = std::ptr::read_unaligned(src.add(len - 4) as *const u32);
                    std::ptr::write_unaligned(dst as *mut u32, a);
                    std::ptr::write_unaligned(dst.add(len - 4) as *mut u32, b);
                }
                _ => std::ptr::copy_nonoverlapping(src, dst, len),
            }
        }
        self.len += len;
        Ok(())
    }

    #[cold]
    fn grow(&mut self, py: Python<'_>, required: usize) -> PyResult<()> {
        let capacity = required.max(self.capacity * 2);
        self.resize(py, capacity)?;
        self.capacity = capacity;
        Ok(())
    }

    fn resize(&mut self, py: Python<'_>, size: usize) -> PyResult<()> {
        // SAFETY: we hold the only reference to `obj`, which `_PyBytes_Resize`
        // requires. On failure it frees the object and stores null, so we clear
        // `obj` to avoid a double free in `Drop`.
        unsafe {
            let failed =
                pyo3::ffi::_PyBytes_Resize(&mut self.obj, size as pyo3::ffi::Py_ssize_t) != 0;
            if failed {
                self.obj = std::ptr::null_mut();
                return Err(Self::err(py));
            }
            self.data = pyo3::ffi::PyBytes_AS_STRING(self.obj) as *mut u8;
        }
        Ok(())
    }

    fn finish(mut self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        if self.len != self.capacity {
            self.resize(py, self.len)?;
        }
        let obj = std::mem::replace(&mut self.obj, std::ptr::null_mut());
        // SAFETY: `obj` is a non-null owned reference to a `bytes` object, and
        // clearing `self.obj` transfers that ownership out of the buffer.
        Ok(unsafe { Bound::from_owned_ptr(py, obj).cast_into_unchecked::<PyBytes>() }.unbind())
    }

    fn err(py: Python<'_>) -> PyErr {
        PyErr::take(py).unwrap_or_else(|| {
            pyo3::exceptions::PyMemoryError::new_err("failed to allocate decode buffer")
        })
    }
}

impl Drop for BytesBuf {
    fn drop(&mut self) {
        if !self.obj.is_null() {
            // SAFETY: `obj` is an owned reference and the GIL is held for the
            // whole lifetime of a `BytesBuf` (it is only used inside a
            // `#[pymethods]` body).
            unsafe { pyo3::ffi::Py_DECREF(self.obj) };
        }
    }
}

/// Read a token id from a Python object, reading a plain in-range `int` with a
/// direct CPython C-API call and otherwise falling back to pyo3's `extract`.
#[inline]
fn read_rank(item: &Bound<'_, PyAny>) -> PyResult<Rank> {
    // SAFETY: `item` is a valid, non-null borrowed Python object for the
    // duration of the call, and we hold the GIL (we have a `Bound`).
    let value = unsafe { pyo3::ffi::PyLong_AsUnsignedLong(item.as_ptr()) };
    // `PyLong_AsUnsignedLong` returns `(c_ulong)-1` on error *and* for the
    // legitimate value `c_ulong::MAX`, so the sentinel must always route to the
    // slow path, which disambiguates the two.
    if value != std::os::raw::c_ulong::MAX
        && let Ok(rank) = Rank::try_from(value)
    {
        return Ok(rank);
    }
    // Fall back to `extract` to preserve the exact original error types
    // (`OverflowError` for negative / out-of-range, `TypeError` for non-int).
    // `PyErr_Clear` is a no-op when the sentinel was the legitimate value.
    unsafe { pyo3::ffi::PyErr_Clear() };
    item.extract::<Rank>()
}

#[pyclass(frozen)]
struct TiktokenBuffer {
    tokens: Vec<Rank>,
}

#[pymethods]
impl TiktokenBuffer {
    // Based on https://github.com/PyO3/pyo3/blob/v0.22.2/tests/test_buffer_protocol.rs#L25
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(pyo3::exceptions::PyBufferError::new_err("View is null"));
        }
        if (flags & pyo3::ffi::PyBUF_WRITABLE) == pyo3::ffi::PyBUF_WRITABLE {
            return Err(pyo3::exceptions::PyBufferError::new_err(
                "Object is not writable",
            ));
        }
        unsafe {
            let view_ref = &mut *view;
            view_ref.obj = slf.clone().into_any().into_ptr();

            let data = &slf.borrow().tokens;
            view_ref.buf = data.as_ptr() as *mut std::os::raw::c_void;
            view_ref.len = (data.len() * std::mem::size_of::<Rank>()) as isize;
            view_ref.readonly = 1;
            view_ref.itemsize = std::mem::size_of::<Rank>() as isize;
            view_ref.format = if (flags & pyo3::ffi::PyBUF_FORMAT) == pyo3::ffi::PyBUF_FORMAT {
                let msg = std::ffi::CString::new("I").unwrap();
                msg.into_raw()
            } else {
                std::ptr::null_mut()
            };
            view_ref.ndim = 1;
            view_ref.shape = if (flags & pyo3::ffi::PyBUF_ND) == pyo3::ffi::PyBUF_ND {
                &mut view_ref.len
            } else {
                std::ptr::null_mut()
            };
            view_ref.strides = if (flags & pyo3::ffi::PyBUF_STRIDES) == pyo3::ffi::PyBUF_STRIDES {
                &mut view_ref.itemsize
            } else {
                std::ptr::null_mut()
            };
            view_ref.suboffsets = std::ptr::null_mut();
            view_ref.internal = std::ptr::null_mut();
        }

        Ok(())
    }

    unsafe fn __releasebuffer__(&self, view: *mut pyo3::ffi::Py_buffer) {
        // Note that Py_buffer doesn't have a Drop impl
        unsafe {
            let view_ref = &mut *view;
            if !view_ref.format.is_null() {
                std::mem::drop(std::ffi::CString::from_raw(view_ref.format));
            }
        }
    }
}

#[pymodule(gil_used = false)]
fn _tiktoken(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<CoreBPE>()?;
    Ok(())
}
