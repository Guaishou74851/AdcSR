"""
CoreML Conversion Script for AdcSR Model
Converts UNet and Decoder components to CoreML format for iOS benchmarking.
"""

import torch
import coremltools as ct
from coremltools.models.neural_network import quantization_utils
import copy
import argparse
from pathlib import Path
from diffusers import StableDiffusionPipeline
from diffusers.models.autoencoders.vae import Decoder

from model import Net, PixelUnshuffle


class UNetWrapper(torch.nn.Module):
    """Wrapper for standalone UNet conversion"""
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, x):
        # UNet forward pass without timestep or encoder_hidden_states
        return self.unet(x, timestep=None, encoder_hidden_states=None, return_dict=False)[0]


class DecoderWrapper(torch.nn.Module):
    """Wrapper for standalone Decoder conversion"""
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, z):
        # Decoder forward pass
        return self.decoder(z)


class NetWrapper(torch.nn.Module):
    """Wrapper for complete Net model with preprocessing"""
    def __init__(self, net, include_pixel_unshuffle=True):
        super().__init__()
        self.net = net
        self.include_pixel_unshuffle = include_pixel_unshuffle
        if include_pixel_unshuffle:
            self.pixel_unshuffle = PixelUnshuffle(2)

    def forward(self, x):
        # x: RGB image tensor (B, 3, H, W) normalized to [-1, 1]
        if self.include_pixel_unshuffle:
            x = self.pixel_unshuffle(x)
        return self.net(x)


def load_model(weights_path="./weight/net_params_200.pkl", device="cpu"):
    """Load the trained AdcSR model"""
    print(f"Loading model from {weights_path}...")

    # Load base Stable Diffusion model
    print("Loading Stable Diffusion 2.1 base model...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-2-1-base",
        torch_dtype=torch.float32
    )

    # Create decoder with custom configuration
    print("Creating decoder...")
    decoder = Decoder(
        in_channels=4,
        out_channels=3,
        up_block_types=["UpDecoderBlock2D"] * 4,
        block_out_channels=[64, 128, 256, 256],
        layers_per_block=2,
        norm_num_groups=32,
        act_fn="silu",
    )

    # Load pre-pruned decoder weights
    decoder_ckpt = torch.load("./weight/pretrained/halfDecoder.ckpt", map_location="cpu")
    decoder.load_state_dict(decoder_ckpt, strict=True)

    # Create Net model
    print("Creating Net model...")
    model = Net(pipe.unet, copy.deepcopy(decoder))

    # Load trained weights
    print(f"Loading trained weights...")
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)

    model.eval()
    model.to(device)

    print("Model loaded successfully!")
    return model


def convert_unet_to_coreml(model, output_path="./coreml_models/unet.mlpackage",
                           input_shape=(1, 16, 64, 64)):
    """Convert UNet component to CoreML"""
    print("\n" + "="*60)
    print("Converting UNet to CoreML...")
    print("="*60)

    # Wrap UNet for standalone conversion
    unet_wrapper = UNetWrapper(model.unet)
    unet_wrapper.eval()

    # Create example input
    example_input = torch.randn(*input_shape)

    # Trace the model
    print(f"Tracing UNet with input shape: {input_shape}")
    traced_unet = torch.jit.trace(unet_wrapper, example_input)

    # Convert to CoreML
    print("Converting to CoreML format...")
    unet_coreml = ct.convert(
        traced_unet,
        inputs=[ct.TensorType(name="latent_input", shape=input_shape)],
        outputs=[ct.TensorType(name="unet_output")],
        minimum_deployment_target=ct.target.iOS15,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16
    )

    # Save model
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    unet_coreml.save(str(output_path))

    print(f"✓ UNet saved to: {output_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Model size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

    return unet_coreml


def convert_decoder_to_coreml(model, output_path="./coreml_models/decoder.mlpackage",
                               input_shape=(1, 4, 64, 64)):
    """Convert Decoder component to CoreML"""
    print("\n" + "="*60)
    print("Converting Decoder to CoreML...")
    print("="*60)

    # Wrap Decoder for standalone conversion
    decoder_wrapper = DecoderWrapper(model.decoder)
    decoder_wrapper.eval()

    # Create example input
    example_input = torch.randn(*input_shape)

    # Trace the model
    print(f"Tracing Decoder with input shape: {input_shape}")
    traced_decoder = torch.jit.trace(decoder_wrapper, example_input)

    # Convert to CoreML
    print("Converting to CoreML format...")
    decoder_coreml = ct.convert(
        traced_decoder,
        inputs=[ct.TensorType(name="latent_input", shape=input_shape)],
        outputs=[ct.TensorType(name="image_output")],
        minimum_deployment_target=ct.target.iOS15,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16
    )

    # Save model
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    decoder_coreml.save(str(output_path))

    print(f"✓ Decoder saved to: {output_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Output shape: (1, 3, {input_shape[2]*8}, {input_shape[3]*8}) (8x upsampling)")
    print(f"  Model size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

    return decoder_coreml


def convert_complete_net_to_coreml(model, output_path="./coreml_models/net_complete.mlpackage",
                                    input_shape=(1, 3, 128, 128), include_preprocessing=True):
    """Convert complete Net model to CoreML (with or without PixelUnshuffle)"""
    print("\n" + "="*60)
    print("Converting Complete Net Model to CoreML...")
    print("="*60)

    # Wrap complete model
    net_wrapper = NetWrapper(model, include_pixel_unshuffle=include_preprocessing)
    net_wrapper.eval()

    # Create example input
    example_input = torch.randn(*input_shape)

    # Trace the model
    print(f"Tracing Net with input shape: {input_shape}")
    print(f"  PixelUnshuffle preprocessing: {'Included' if include_preprocessing else 'Not included'}")
    traced_net = torch.jit.trace(net_wrapper, example_input)

    # Test traced model
    with torch.no_grad():
        pytorch_output = traced_net(example_input)

    print(f"  Output shape: {pytorch_output.shape}")

    # Convert to CoreML
    print("Converting to CoreML format...")
    net_coreml = ct.convert(
        traced_net,
        inputs=[ct.TensorType(name="input_image", shape=input_shape)],
        outputs=[ct.TensorType(name="sr_image")],
        minimum_deployment_target=ct.target.iOS15,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16
    )

    # Save model
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net_coreml.save(str(output_path))

    print(f"✓ Complete Net saved to: {output_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Output shape: {pytorch_output.shape}")
    print(f"  Model size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

    return net_coreml


def verify_conversion(pytorch_model, coreml_model, example_input):
    """Verify CoreML model outputs match PyTorch outputs"""
    print("\nVerifying conversion accuracy...")

    # PyTorch inference
    with torch.no_grad():
        pytorch_output = pytorch_model(example_input).numpy()

    # CoreML inference
    coreml_input = {"input_image": example_input.numpy()}
    coreml_output = coreml_model.predict(coreml_input)
    coreml_output_array = list(coreml_output.values())[0]

    # Calculate difference
    max_diff = np.abs(pytorch_output - coreml_output_array).max()
    mean_diff = np.abs(pytorch_output - coreml_output_array).mean()

    print(f"  Max difference: {max_diff:.6f}")
    print(f"  Mean difference: {mean_diff:.6f}")

    if max_diff < 1e-3:
        print("  ✓ Conversion verified successfully!")
    else:
        print("  ⚠ Warning: Large difference detected. Manual verification recommended.")

    return max_diff, mean_diff


def create_quantized_versions(model_path, output_dir="./coreml_models/quantized"):
    """Create quantized versions of the model for smaller file sizes"""
    print("\n" + "="*60)
    print("Creating Quantized Versions...")
    print("="*60)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(model_path)
    model = ct.models.MLModel(str(model_path))

    # 8-bit quantization
    print("Creating 8-bit quantized version...")
    model_int8_path = output_dir / f"{model_path.stem}_int8.mlpackage"
    model_int8 = quantization_utils.quantize_weights(model, nbits=8)
    model_int8.save(str(model_int8_path))
    print(f"  ✓ Saved to: {model_int8_path}")
    print(f"    Size: {model_int8_path.stat().st_size / 1024 / 1024:.2f} MB")

    # 4-bit quantization (more aggressive)
    print("Creating 4-bit quantized version...")
    model_int4_path = output_dir / f"{model_path.stem}_int4.mlpackage"
    model_int4 = quantization_utils.quantize_weights(model, nbits=4)
    model_int4.save(str(model_int4_path))
    print(f"  ✓ Saved to: {model_int4_path}")
    print(f"    Size: {model_int4_path.stat().st_size / 1024 / 1024:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="Convert AdcSR models to CoreML")
    parser.add_argument("--weights", type=str, default="./weight/net_params_200.pkl",
                        help="Path to trained model weights")
    parser.add_argument("--output-dir", type=str, default="./coreml_models",
                        help="Output directory for CoreML models")
    parser.add_argument("--input-height", type=int, default=128,
                        help="Input image height for Net conversion")
    parser.add_argument("--input-width", type=int, default=128,
                        help="Input image width for Net conversion")
    parser.add_argument("--unet-height", type=int, default=64,
                        help="UNet input height (after PixelUnshuffle)")
    parser.add_argument("--unet-width", type=int, default=64,
                        help="UNet input width (after PixelUnshuffle)")
    parser.add_argument("--convert-unet", action="store_true",
                        help="Convert UNet component")
    parser.add_argument("--convert-decoder", action="store_true",
                        help="Convert Decoder component")
    parser.add_argument("--convert-net", action="store_true",
                        help="Convert complete Net model")
    parser.add_argument("--convert-all", action="store_true",
                        help="Convert all components")
    parser.add_argument("--quantize", action="store_true",
                        help="Create quantized versions (8-bit and 4-bit)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device to use (cpu or cuda)")

    args = parser.parse_args()

    # If no specific conversion flags, convert all
    if not (args.convert_unet or args.convert_decoder or args.convert_net or args.convert_all):
        args.convert_all = True

    print("="*60)
    print("AdcSR CoreML Conversion Script")
    print("="*60)
    print(f"Weights: {args.weights}")
    print(f"Output directory: {args.output_dir}")
    print(f"Device: {args.device}")
    print("="*60)

    # Load model
    model = load_model(args.weights, args.device)

    output_dir = Path(args.output_dir)
    converted_models = []

    # Convert UNet
    if args.convert_unet or args.convert_all:
        unet_path = output_dir / "unet.mlpackage"
        unet_shape = (1, 16, args.unet_height, args.unet_width)
        convert_unet_to_coreml(model, unet_path, unet_shape)
        converted_models.append(("UNet", unet_path))

    # Convert Decoder
    if args.convert_decoder or args.convert_all:
        decoder_path = output_dir / "decoder.mlpackage"
        decoder_shape = (1, 4, args.unet_height, args.unet_width)
        convert_decoder_to_coreml(model, decoder_path, decoder_shape)
        converted_models.append(("Decoder", decoder_path))

    # Convert complete Net
    if args.convert_net or args.convert_all:
        net_path = output_dir / "net_complete.mlpackage"
        net_shape = (1, 3, args.input_height, args.input_width)
        convert_complete_net_to_coreml(model, net_path, net_shape, include_preprocessing=True)
        converted_models.append(("Complete Net", net_path))

        # Also create version without preprocessing
        net_no_preproc_path = output_dir / "net_no_preprocessing.mlpackage"
        net_no_preproc_shape = (1, 12, args.unet_height, args.unet_width)
        convert_complete_net_to_coreml(model, net_no_preproc_path, net_no_preproc_shape,
                                       include_preprocessing=False)
        converted_models.append(("Net (no preprocessing)", net_no_preproc_path))

    # Create quantized versions
    if args.quantize:
        for model_name, model_path in converted_models:
            print(f"\nQuantizing {model_name}...")
            try:
                create_quantized_versions(model_path, output_dir / "quantized")
            except Exception as e:
                print(f"  ⚠ Warning: Quantization failed for {model_name}: {e}")

    # Summary
    print("\n" + "="*60)
    print("Conversion Complete!")
    print("="*60)
    print(f"Converted models saved to: {output_dir}")
    print("\nConverted models:")
    for model_name, model_path in converted_models:
        if model_path.exists():
            size_mb = model_path.stat().st_size / 1024 / 1024
            print(f"  ✓ {model_name}: {model_path.name} ({size_mb:.2f} MB)")

    print("\n" + "="*60)
    print("Usage in iOS:")
    print("="*60)
    print("""
1. Add the .mlpackage files to your Xcode project
2. Load the model:

   import CoreML

   let model = try! net_complete()

3. Prepare input (normalize to [-1, 1]):

   let input = try! MLMultiArray(shape: [1, 3, 128, 128], dataType: .float32)
   // Fill input with normalized pixel values

4. Run inference:

   let output = try! model.prediction(input_image: input)
   let srImage = output.sr_image

5. For benchmarking, use MLModel's prediction options to measure performance.
""")

    print("\nFor optimal iOS performance:")
    print("  - Use Neural Engine: Models are optimized for ANE")
    print("  - Test quantized versions for size/speed trade-offs")
    print("  - Batch size of 1 is recommended for mobile devices")
    print("  - Consider using smaller input sizes (64x64 or 96x96) for faster inference")


if __name__ == "__main__":
    import numpy as np
    main()
