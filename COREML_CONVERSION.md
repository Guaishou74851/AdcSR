# CoreML Conversion Guide for AdcSR

This guide explains how to convert the AdcSR super-resolution model to CoreML format for iOS deployment and benchmarking.

## Overview

The AdcSR model consists of two main components:
- **UNet**: Modified from Stable Diffusion 2.1 (16 input channels → 342 output channels)
- **Decoder**: VAE decoder for upsampling (4 input channels → 3 RGB output channels)

The conversion script can export:
1. UNet component alone
2. Decoder component alone
3. Complete Net model (UNet + Decoder)
4. Complete Net with PixelUnshuffle preprocessing

## Prerequisites

### 1. Install Dependencies

```bash
# Install CoreML conversion requirements
pip install -r requirements_coreml.txt
```

### 2. Download Model Weights

Ensure you have the following weights in the `weight/` directory:
- `weight/net_params_200.pkl` - Trained AdcSR model
- `weight/pretrained/halfDecoder.ckpt` - Pre-pruned decoder weights
- The script will automatically download Stable Diffusion 2.1 base model if needed

## Basic Usage

### Convert All Components

```bash
python convert_to_coreml.py --convert-all
```

This will create:
- `coreml_models/unet.mlpackage` - UNet component
- `coreml_models/decoder.mlpackage` - Decoder component
- `coreml_models/net_complete.mlpackage` - Complete model with preprocessing
- `coreml_models/net_no_preprocessing.mlpackage` - Complete model without preprocessing

### Convert Specific Components

```bash
# Convert only UNet
python convert_to_coreml.py --convert-unet

# Convert only Decoder
python convert_to_coreml.py --convert-decoder

# Convert only complete Net
python convert_to_coreml.py --convert-net
```

### Custom Input Sizes

```bash
# For 256x256 input images
python convert_to_coreml.py --convert-all --input-height 256 --input-width 256

# For 64x64 input images (faster inference)
python convert_to_coreml.py --convert-all --input-height 64 --input-width 64
```

### Create Quantized Versions

Quantization reduces model size with minimal quality loss:

```bash
# Create 8-bit and 4-bit quantized versions
python convert_to_coreml.py --convert-all --quantize
```

This creates additional models in `coreml_models/quantized/`:
- `*_int8.mlpackage` - 8-bit quantized (smaller, slightly faster)
- `*_int4.mlpackage` - 4-bit quantized (smallest, fastest, more quality loss)

## Benchmarking

### Benchmark on Development Machine

```bash
# Benchmark all converted models
python benchmark_coreml.py

# Benchmark specific model
python benchmark_coreml.py --model net_complete.mlpackage

# Custom benchmark settings
python benchmark_coreml.py --iterations 50 --warmup 10 --input-height 256 --input-width 256
```

The benchmark script will:
- Measure inference time (mean, median, min, max, p95, p99)
- Calculate throughput (images/second)
- Save results to `benchmark_results.json`

**Note:** Desktop benchmarks are run on CPU/GPU, not iOS Neural Engine. Actual iOS performance may differ significantly (typically 2-10x faster on Neural Engine).

### Benchmark on iOS Device

For accurate iOS benchmarks, use Xcode's Performance testing:

1. Add the `.mlpackage` to your Xcode project
2. Use `XCTest` with `measure` blocks:

```swift
import XCTest
import CoreML

class ModelBenchmarkTests: XCTestCase {
    func testModelPerformance() throws {
        let model = try net_complete()
        let input = try MLMultiArray(shape: [1, 3, 128, 128], dataType: .float32)

        // Fill input with random data
        for i in 0..<(3 * 128 * 128) {
            input[i] = NSNumber(value: Float.random(in: -1...1))
        }

        measure {
            _ = try! model.prediction(input_image: input)
        }
    }
}
```

## Using CoreML Models in iOS

### Swift Example

```swift
import CoreML
import Vision

// 1. Load the model
let model = try! net_complete()

// 2. Prepare input image
func prepareImage(_ image: UIImage) -> MLMultiArray? {
    guard let cgImage = image.cgImage else { return nil }

    // Resize to model input size (e.g., 128x128)
    let size = CGSize(width: 128, height: 128)
    UIGraphicsBeginImageContext(size)
    image.draw(in: CGRect(origin: .zero, size: size))
    let resizedImage = UIGraphicsGetImageFromCurrentImageContext()
    UIGraphicsEndImageContext()

    // Convert to MLMultiArray and normalize to [-1, 1]
    let input = try! MLMultiArray(shape: [1, 3, 128, 128], dataType: .float32)

    // Fill input array with normalized pixel values
    // (Implementation depends on your preprocessing needs)

    return input
}

// 3. Run inference
func superResolve(_ image: UIImage) -> UIImage? {
    guard let input = prepareImage(image) else { return nil }

    let output = try! model.prediction(input_image: input)
    let srArray = output.sr_image

    // Convert MLMultiArray back to UIImage
    // (Implementation depends on your postprocessing needs)

    return convertToImage(srArray)
}
```

### Objective-C Example

```objc
#import <CoreML/CoreML.h>
#import "net_complete.h"

// 1. Load model
NSError *error = nil;
net_complete *model = [[net_complete alloc] init];

// 2. Create input
MLMultiArray *input = [[MLMultiArray alloc] initWithShape:@[@1, @3, @128, @128]
                                                 dataType:MLMultiArrayDataTypeFloat32
                                                    error:&error];

// 3. Run inference
net_completeOutput *output = [model predictionFromInput_image:input error:&error];
MLMultiArray *srImage = output.sr_image;
```

## Model Architecture Details

### Input/Output Specifications

| Model | Input Shape | Output Shape | Description |
|-------|-------------|--------------|-------------|
| UNet | (1, 16, H, W) | (1, 342, H, W) | Core feature extraction |
| Decoder | (1, 4, H, W) | (1, 3, 8H, 8W) | 8x spatial upsampling |
| Net (with preprocessing) | (1, 3, H, W) | (1, 3, 4H, 4W) | End-to-end 4x super-resolution |
| Net (no preprocessing) | (1, 12, H/2, W/2) | (1, 3, 4H, 4W) | Without PixelUnshuffle |

### Preprocessing Requirements

For `net_complete.mlpackage` (with preprocessing):
- Input: RGB image, shape (1, 3, H, W)
- Value range: [-1, 1] normalized
- Recommended sizes: 64x64, 128x128, 256x256

For `net_no_preprocessing.mlpackage`:
- Input: After PixelUnshuffle, shape (1, 12, H/2, W/2)
- Value range: [-1, 1] normalized
- Use if implementing custom preprocessing in Swift

### Postprocessing

- Output: RGB image, shape (1, 3, 4H, 4W)
- Value range: [-1, 1] normalized
- Convert to [0, 255] for display: `pixel = (value + 1) * 127.5`

## Performance Optimization Tips

### 1. Input Size Selection
- **64x64**: Fastest, suitable for real-time applications
- **128x128**: Balanced speed/quality
- **256x256**: Best quality, slower

### 2. Quantization Trade-offs
- **FP16 (default)**: Best quality, moderate size
- **INT8**: ~50% size reduction, <1% quality loss
- **INT4**: ~75% size reduction, 1-3% quality loss

### 3. iOS Neural Engine Optimization
- Models are compiled for `mlprogram` format (iOS 15+)
- Uses `FLOAT16` precision for ANE compatibility
- Batch size of 1 is optimal for mobile devices

### 4. Memory Management
- Load model once, reuse for multiple inferences
- Consider using `MLModelConfiguration` for compute unit selection:

```swift
let config = MLModelConfiguration()
config.computeUnits = .all  // Use Neural Engine when possible

let model = try! net_complete(configuration: config)
```

## Troubleshooting

### Issue: "Model too large for device"
- Use quantized versions (`int8` or `int4`)
- Reduce input size
- Consider splitting into UNet + Decoder components

### Issue: "Slow inference on device"
- Ensure Neural Engine is being used (check Xcode Instruments)
- Try quantized versions
- Reduce input size
- Verify `computeUnits` is set to `.all`

### Issue: "Conversion fails"
- Ensure all dependencies are installed: `pip install -r requirements_coreml.txt`
- Check that model weights exist: `./weight/net_params_200.pkl`
- Verify PyTorch version compatibility: `torch==2.4.1`

### Issue: "Output quality differs from PyTorch"
- Small differences (<1e-3) are expected due to FP16 precision
- Larger differences may indicate:
  - Incorrect input normalization
  - Missing preprocessing steps
  - Quantization artifacts (try FP16 version)

## Advanced Usage

### Custom Model Architecture

If you've modified the model architecture, update the conversion script:

```python
# In convert_to_coreml.py

# Modify input shapes
unet_shape = (1, YOUR_CHANNELS, HEIGHT, WIDTH)

# Modify decoder configuration
decoder = Decoder(
    in_channels=YOUR_IN_CHANNELS,
    out_channels=YOUR_OUT_CHANNELS,
    # ... other parameters
)
```

### Debugging Conversion

Enable verbose logging:

```python
# In convert_to_coreml.py
coreml_model = ct.convert(
    traced_model,
    inputs=[...],
    outputs=[...],
    debug=True  # Enable debug output
)
```

### Testing Numerical Accuracy

```python
import torch
import coremltools as ct

# Load models
pytorch_model = load_model()
coreml_model = ct.models.MLModel("coreml_models/net_complete.mlpackage")

# Create test input
test_input = torch.randn(1, 3, 128, 128)

# Compare outputs
pytorch_output = pytorch_model(test_input).detach().numpy()
coreml_output = coreml_model.predict({"input_image": test_input.numpy()})

diff = np.abs(pytorch_output - coreml_output["sr_image"]).max()
print(f"Max difference: {diff}")
```

## Citation

If you use this conversion in your research, please cite:

```bibtex
@article{adcsr2024,
  title={AdcSR: Efficient Super-Resolution via Distillation},
  author={...},
  journal={...},
  year={2024}
}
```

## License

Same as the main AdcSR project.

## Support

For issues related to:
- **CoreML conversion**: Open an issue with the "coreml" label
- **iOS integration**: Check Apple's CoreML documentation
- **Model architecture**: Refer to main AdcSR repository

## Changelog

### v1.0.0 (2026-01-18)
- Initial CoreML conversion script
- Support for UNet, Decoder, and complete Net models
- Benchmarking utilities
- Quantization support (INT8, INT4)
- iOS 15+ compatibility
