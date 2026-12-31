//! Whose tensors somebody wants, and on which device.

use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::gpu::LEAST;
use super::{Gpu, Library};
use crate::{Array, DType, intern};

/// Which tensors to make of numbers, and where. A clone costs nothing.
#[derive(Clone)]
pub struct Goal {
    library: Library,
    /// Of this library, or None for the memory of this computer.
    device: Option<Arc<Py<PyAny>>>,
}

impl From<Library> for Goal {
    fn from(library: Library) -> Goal {
        Goal { library, device: None }
    }
}

impl Goal {
    /// `device` is what the library itself takes for one: `torch.device` or its name, one of `jax.devices()` or a
    /// sharding. For JAX there are names as well, such as "gpu", "cuda:1" or "tpu", which count the devices of this
    /// process. Without a device, or with that of the CPU, tensors stay in the memory where they are made.
    pub fn new(library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<Goal> {
        let Some(device) = device else {
            return Ok(library.into());
        };
        let device = match library {
            Library::PyTorch => of_torch(&device)?,
            Library::Jax => of_jax(&device)?,
            Library::NumPy | Library::Nobody => {
                return Err(PyTypeError::new_err(
                    "device is for tensors of PyTorch and arrays of JAX. All others are in the memory of the CPU",
                ));
            }
        };
        Ok(Goal {
            library,
            device: device.map(|device| Arc::new(device.unbind())),
        })
    }

    /// The same, unless somebody wants something else this time. Another library has its tensors on the CPU if there is
    /// no device with it.
    pub fn or(&self, library: Option<Library>, device: Option<Bound<'_, PyAny>>) -> PyResult<Goal> {
        match (library, device) {
            (None, None) => Ok(self.clone()),
            (library, device) => Goal::new(library.unwrap_or(self.library), device),
        }
    }

    /// Whose tensors these are.
    pub fn library(&self) -> Library {
        self.library
    }

    /// Where they are, if that is not the memory of this computer.
    pub fn device<'py>(&self, py: Python<'py>) -> Option<&Bound<'py, PyAny>> {
        self.device.as_ref().map(|device| device.bind(py))
    }

    /// The names of the library and the device, for a process where nothing else goes. [`Goal::new`] takes them there.
    pub fn names(&self, py: Python<'_>) -> PyResult<(Option<&'static str>, Option<String>)> {
        let name = |device: &Bound<'_, PyAny>| match self.library {
            Library::Jax => name_of_jax(device),
            _ => device.str()?.extract(),
        };
        Ok((self.library.name(), self.device(py).map(name).transpose()?))
    }

    /// An error if there are no such numbers in this library or on this device, for whoever wants to know that before a
    /// long read. Nothing here makes others of them without a word.
    pub fn check(&self, py: Python<'_>, dtype: DType) -> PyResult<()> {
        let half = match dtype {
            DType::Float64 => "float32",
            DType::Complex128 => "complex64",
            DType::Int64 => "int32",
            DType::UInt64 => "uint32",
            DType::BFloat16 if self.library == Library::NumPy => {
                return Err(PyTypeError::new_err("NumPy has no bfloat16"));
            }
            _ => return Ok(()),
        };
        let text = match self.library {
            Library::Jax => {
                let find = py.import(intern!(py, "jax.dtypes"))?;
                let made = find.call_method1(intern!(py, "canonicalize_dtype"), (dtype.name(),))?;
                let made: String = made.getattr(intern!(py, "name"))?.extract()?;
                if made == dtype.name() {
                    return Ok(());
                }
                return Err(changed(&made, dtype));
            }
            Library::PyTorch if matches!(dtype, DType::Float64 | DType::Complex128) => match self.device(py) {
                Some(device) if device.getattr(intern!(py, "type"))?.eq("mps")? => {
                    format!(
                        "the GPU of a Mac has no {}. Ask for {half}, which has 7 digits, or for tensors on the CPU",
                        dtype.name()
                    )
                }
                _ => return Ok(()),
            },
            _ => return Ok(()),
        };
        Err(PyTypeError::new_err(text))
    }

    /// Get ready to bring some arrays there.
    pub fn begin<'py>(&self, py: Python<'py>) -> Delivery<'py> {
        Delivery {
            py,
            goal: self.clone(),
            gpu: None,
        }
    }

    /// These numbers as a tensor. For several of them, there is [`Goal::begin`].
    pub fn give<'py>(&self, py: Python<'py>, array: Array) -> PyResult<Bound<'py, PyAny>> {
        let mut delivery = self.begin(py);
        let made = delivery.give(array)?;
        delivery.finish()?;
        Ok(made)
    }
}

/// What JAX says of numbers with 64 bits, unless somebody has turned them on.
pub(super) fn changed(made: &str, dtype: DType) -> PyErr {
    PyTypeError::new_err(format!(
        "jax made {made} of {}, which changes numbers. Let JAX have 64 bits, with \
         jax.config.update(\"jax_enable_x64\", True), or ask for 32 if you can",
        dtype.name()
    ))
}

fn of_torch<'py>(device: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = device.py();
    let torch = py.import(intern!(py, "torch"))?;
    let device = torch.call_method1(intern!(py, "device"), (device,))?;
    let is_here = device.getattr(intern!(py, "type"))?.eq("cpu")?;
    Ok((!is_here).then_some(device))
}

/// The devices of this process of one kind.
fn all_of_jax<'py>(py: Python<'py>, kind: &str) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let settings = PyDict::new(py);
    settings.set_item(intern!(py, "backend"), kind)?;
    let jax = py.import(intern!(py, "jax"))?;
    jax.call_method(intern!(py, "local_devices"), (), Some(&settings))?
        .extract()
}

fn of_jax<'py>(device: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = device.py();
    if let Ok(name) = device.extract::<String>() {
        let (kind, number) = name.split_once(':').unwrap_or((&name, "0"));
        let Ok(number) = number.parse::<usize>() else {
            let text = format!("{name:?} is no device. It is a kind and maybe a number, such as \"gpu\" or \"cuda:1\"");
            return Err(PyValueError::new_err(text));
        };
        let mut all = all_of_jax(py, kind)?;
        if number >= all.len() {
            let text = format!(
                "there is no device {name}, because JAX has {} of the kind {kind} here",
                all.len()
            );
            return Err(PyValueError::new_err(text));
        }
        return Ok((kind != "cpu" || number > 0).then(|| all.swap_remove(number)));
    }
    let jax = py.import(intern!(py, "jax"))?;
    if device.is_instance(&jax.getattr("Device")?)? {
        let is_here = device.getattr(intern!(py, "platform"))?.eq("cpu")? && all_of_jax(py, "cpu")?[0].eq(device)?;
        return Ok((!is_here).then(|| device.clone()));
    }
    if device.is_instance(&jax.getattr("sharding")?.getattr("Sharding")?)? {
        return Ok(Some(device.clone()));
    }
    let text = format!(
        "a device of JAX is a name such as \"cuda:0\", one of jax.devices(), or a sharding, and not {}",
        device.get_type().name()?
    );
    Err(PyTypeError::new_err(text))
}

fn name_of_jax(device: &Bound<'_, PyAny>) -> PyResult<String> {
    let py = device.py();
    if let Some(kind) = device.getattr_opt(intern!(py, "platform"))? {
        let kind: String = kind.extract()?;
        for (number, other) in all_of_jax(py, &kind)?.iter().enumerate() {
            if other.eq(device)? {
                return Ok(format!("{kind}:{number}"));
            }
        }
    }
    let text = format!(
        "{} is only known in this process. Name a device in the other one",
        device.repr()?
    );
    Err(PyTypeError::new_err(text))
}

/// Arrays on their way to where somebody wants them. What it has given is only complete after [`Delivery::finish`].
pub struct Delivery<'py> {
    py: Python<'py>,
    goal: Goal,
    /// None if nobody has needed it, and Some(None) if the library has to find a way.
    gpu: Option<Option<Gpu<'py>>>,
}

impl<'py> Delivery<'py> {
    /// The GPU, for somebody who has so many bytes for it, and brings them while others come. It is None if there is
    /// none that we know how to feed, or if [`Delivery::give`] is as quick.
    pub fn gpu(&mut self, bytes: usize) -> PyResult<Option<&mut Gpu<'py>>> {
        if bytes < LEAST || self.goal.library != Library::PyTorch {
            return Ok(None);
        }
        let Some(device) = self.goal.device(self.py) else {
            return Ok(None);
        };
        if self.gpu.is_none() {
            self.gpu = Some(Gpu::for_bytes(device, bytes)?);
        }
        Ok(self.gpu.as_mut().and_then(Option::as_mut))
    }

    /// Numbers that are in memory already, as a tensor.
    pub fn give(&mut self, array: Array) -> PyResult<Bound<'py, PyAny>> {
        let py = self.py;
        self.goal.check(py, array.dtype())?;
        if let Some(gpu) = self.gpu(array.bytes().len())? {
            return gpu.send(array.dtype(), array.shape(), array.bytes());
        }
        let here = array.into_python(py, self.goal.library)?;
        match self.goal.device(py) {
            Some(device) if self.goal.library == Library::Jax => {
                let jax = py.import(intern!(py, "jax"))?;
                jax.call_method1(intern!(py, "device_put"), (here, device))
            }
            Some(device) => here.call_method1(intern!(py, "to"), (device,)),
            None => Ok(here),
        }
    }

    /// Wait until everything has arrived.
    pub fn finish(self) -> PyResult<()> {
        self.gpu.flatten().map_or(Ok(()), Gpu::finish)
    }
}

impl Array {
    /// The numbers as a tensor of PyTorch on this device.
    pub fn into_torch_on<'py>(self, device: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        Goal::new(Library::PyTorch, Some(device.clone()))?.give(device.py(), self)
    }
}
