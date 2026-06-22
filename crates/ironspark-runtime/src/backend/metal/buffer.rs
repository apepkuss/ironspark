//! Safe Metal buffer wrapper.

use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::backend::metal::{call_native, sys, MetalRuntime};
use crate::error::RuntimeError;
use crate::Result;

/// Metal buffer owned by the native backend.
pub struct MetalBuffer<'rt> {
    raw: NonNull<sys::IsMetalBuffer>,
    byte_len: usize,
    _runtime: PhantomData<&'rt MetalRuntime>,
}

impl<'rt> MetalBuffer<'rt> {
    pub(super) fn alloc(runtime: &'rt MetalRuntime, byte_len: usize) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        call_native(|err| unsafe {
            sys::is_metal_buffer_alloc(
                runtime.as_raw(),
                byte_len,
                &mut raw,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Self::from_raw(raw, byte_len)
    }

    pub(super) fn from_f32_slice(runtime: &'rt MetalRuntime, values: &[f32]) -> Result<Self> {
        Self::from_bytes(runtime, bytemuck_slice(values))
    }

    pub(super) fn from_u32_slice(runtime: &'rt MetalRuntime, values: &[u32]) -> Result<Self> {
        Self::from_bytes(runtime, bytemuck_u32_slice(values))
    }

    pub(super) fn from_bytes(runtime: &'rt MetalRuntime, bytes: &[u8]) -> Result<Self> {
        let byte_len = bytes.len();
        let mut raw = std::ptr::null_mut();
        call_native(|err| unsafe {
            sys::is_metal_buffer_from_bytes(
                runtime.as_raw(),
                bytes.as_ptr().cast(),
                byte_len,
                &mut raw,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })?;
        Self::from_raw(raw, byte_len)
    }

    fn from_raw(raw: *mut sys::IsMetalBuffer, byte_len: usize) -> Result<Self> {
        let raw = NonNull::new(raw)
            .ok_or_else(|| RuntimeError::new("native Metal buffer call returned null"))?;
        Ok(Self {
            raw,
            byte_len,
            _runtime: PhantomData,
        })
    }

    /// Logical byte length requested by the Rust caller.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Write an `f32` slice at byte offset 0.
    pub fn write_f32(&self, values: &[f32]) -> Result<()> {
        self.write_bytes(0, bytemuck_slice(values))
    }

    /// Read `count` `f32` values from byte offset 0.
    pub fn read_f32(&self, count: usize) -> Result<Vec<f32>> {
        let byte_len = count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| RuntimeError::new("f32 read byte length overflow"))?;
        if byte_len > self.byte_len {
            return Err(RuntimeError::new(format!(
                "f32 read of {byte_len} bytes exceeds buffer length {}",
                self.byte_len
            ))
            .into());
        }

        let mut values = vec![0.0_f32; count];
        self.read_bytes(0, bytemuck_slice_mut(&mut values))?;
        Ok(values)
    }

    fn write_bytes(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        call_native(|err| unsafe {
            sys::is_metal_buffer_write(
                self.raw.as_ptr(),
                offset,
                bytes.as_ptr().cast(),
                bytes.len(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })
    }

    fn read_bytes(&self, offset: usize, bytes: &mut [u8]) -> Result<()> {
        call_native(|err| unsafe {
            sys::is_metal_buffer_read(
                self.raw.as_ptr(),
                offset,
                bytes.as_mut_ptr().cast(),
                bytes.len(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        })
    }

    pub(super) fn as_raw(&self) -> *mut sys::IsMetalBuffer {
        self.raw.as_ptr()
    }
}

impl Drop for MetalBuffer<'_> {
    fn drop(&mut self) {
        unsafe {
            sys::is_metal_buffer_destroy(self.raw.as_ptr());
        }
    }
}

fn bytemuck_slice(values: &[f32]) -> &[u8] {
    let byte_len = std::mem::size_of_val(values);
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), byte_len) }
}

fn bytemuck_u32_slice(values: &[u32]) -> &[u8] {
    let byte_len = std::mem::size_of_val(values);
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), byte_len) }
}

fn bytemuck_slice_mut(values: &mut [f32]) -> &mut [u8] {
    let byte_len = std::mem::size_of_val(values);
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), byte_len) }
}
