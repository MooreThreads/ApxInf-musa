use std::path::Path;
use std::time::Instant;

use apxinf_core::{Device, Shape, Tensor};
use apxinf_model::auto::LoadOptions;
use apxinf_model::musa_fastwam::{self, FastWamRequest, FastWamRuntime};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

use super::runtime_err;

#[pyclass(unsendable)]
pub(super) struct FastWamRunner {
    model: FastWamRuntime,
}

pub(super) fn load(
    py: Python<'_>,
    path: &Path,
    device: Device,
    options: &LoadOptions,
) -> PyResult<PyObject> {
    let model = musa_fastwam::load(path, device, options).map_err(runtime_err)?;
    Ok(Py::new(py, FastWamRunner { model })?.into_py(py))
}

fn array<'py>(
    py: Python<'py>,
    shape: &[usize],
    values: Vec<f32>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(runtime_err)
        .map(|array| array.into_pyarray_bound(py))
}

#[pymethods]
impl FastWamRunner {
    #[getter]
    fn fastwam_mode(&self) -> &'static str {
        self.model.mode()
    }

    #[getter]
    fn optimizations(&self) -> std::collections::BTreeMap<&'static str, bool> {
        self.model.optimizations()
    }

    #[getter]
    fn model_variant(&self) -> &'static str {
        self.model.mode()
    }

    #[getter]
    fn execution_mode(&self) -> &'static str {
        self.model.execution_mode()
    }

    #[pyo3(name = "_infer_fastwam_preprocessed", signature = (input_image, context, context_mask, proprio, action_noise, video_noise=None))]
    fn infer_fastwam_preprocessed<'py>(
        &mut self,
        py: Python<'py>,
        input_image: PyReadonlyArrayDyn<'py, f32>,
        context: PyReadonlyArrayDyn<'py, f32>,
        context_mask: PyReadonlyArrayDyn<'py, u8>,
        proprio: PyReadonlyArrayDyn<'py, f32>,
        action_noise: PyReadonlyArrayDyn<'py, f32>,
        video_noise: Option<PyReadonlyArrayDyn<'py, f32>>,
    ) -> PyResult<PyObject> {
        self.prepare_fastwam_preprocessed(
            input_image,
            context,
            context_mask,
            proprio,
            action_noise,
            video_noise,
        )?;
        let outputs = self.model.outputs_to_host().map_err(runtime_err)?;
        let result = PyDict::new_bound(py);
        result.set_item(
            "normalized_actions",
            array(
                py,
                &[1, 32, 7],
                outputs.action.to_f32_vec().map_err(runtime_err)?,
            )?,
        )?;
        if let Some(latents) = outputs.video_latents {
            result.set_item(
                "video_latents",
                array(
                    py,
                    latents.shape().dims(),
                    latents.to_f32_vec().map_err(runtime_err)?,
                )?,
            )?;
        }
        if let Some(video) = outputs.decoded_video {
            let values = video
                .to_f32_vec()
                .map_err(runtime_err)?
                .into_iter()
                .map(|value| ((value.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8)
                .collect::<Vec<_>>();
            let mut nhwc = Vec::with_capacity(values.len());
            for frame in 0..9 {
                for y in 0..224 {
                    for x in 0..448 {
                        for channel in 0..3 {
                            let index = ((channel * 9 + frame) * 224 + y) * 448 + x;
                            nhwc.push(values[index]);
                        }
                    }
                }
            }
            let array = numpy::ndarray::ArrayD::from_shape_vec(IxDyn(&[9, 224, 448, 3]), nhwc)
                .map_err(runtime_err)?
                .into_pyarray_bound(py);
            result.set_item("decoded_video", array)?;
        }
        Ok(result.into())
    }

    #[pyo3(name = "prepare_fastwam_preprocessed", signature = (input_image, context, context_mask, proprio, action_noise, video_noise=None))]
    fn prepare_fastwam_preprocessed<'py>(
        &mut self,
        input_image: PyReadonlyArrayDyn<'py, f32>,
        context: PyReadonlyArrayDyn<'py, f32>,
        context_mask: PyReadonlyArrayDyn<'py, u8>,
        proprio: PyReadonlyArrayDyn<'py, f32>,
        action_noise: PyReadonlyArrayDyn<'py, f32>,
        video_noise: Option<PyReadonlyArrayDyn<'py, f32>>,
    ) -> PyResult<()> {
        if context_mask.shape() != [1, 128] {
            return Err(PyValueError::new_err(
                "Fast-WAM context mask must be [1,128]",
            ));
        }
        let mask = context_mask
            .as_slice()
            .map_err(|_| PyValueError::new_err("Fast-WAM context mask must be contiguous"))?;
        let to_tensor = |array: &PyReadonlyArrayDyn<'py, f32>, name: &str| -> PyResult<Tensor> {
            Tensor::from_f32(
                Shape::new(array.shape().to_vec()),
                array.as_slice().map_err(|_| {
                    PyValueError::new_err(format!("Fast-WAM {name} must be contiguous f32"))
                })?,
            )
            .map_err(runtime_err)
        };
        let image = to_tensor(&input_image, "input_image")?;
        let context = to_tensor(&context, "context")?;
        let proprio = to_tensor(&proprio, "proprio")?;
        let action_noise = to_tensor(&action_noise, "action_noise")?;
        let video_noise = video_noise
            .map(|noise| to_tensor(&noise, "video_noise"))
            .transpose()?;
        self.model
            .bind(FastWamRequest {
                image: &image,
                context: &context,
                context_mask: mask,
                proprio: &proprio,
                action_noise: &action_noise,
                video_noise: video_noise.as_ref(),
            })
            .map_err(runtime_err)
    }

    fn _infer_fastwam_prepared(&mut self, py: Python<'_>) -> PyResult<PyObject> {
        self.model.synchronize().map_err(runtime_err)?;
        let start = Instant::now();
        let action = self.model.action_to_host().map_err(runtime_err)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        let result = PyDict::new_bound(py);
        result.set_item("_core_latency_ms", elapsed)?;
        result.set_item(
            "normalized_actions",
            array(py, &[1, 32, 7], action.to_f32_vec().map_err(runtime_err)?)?,
        )?;
        Ok(result.into())
    }
}
