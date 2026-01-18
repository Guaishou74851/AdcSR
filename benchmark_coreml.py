"""
Benchmark CoreML models for iOS performance estimation
"""

import time
import numpy as np
import coremltools as ct
from pathlib import Path
import argparse
import json


def benchmark_model(model_path, input_shape, num_iterations=10, warmup_iterations=3):
    """
    Benchmark a CoreML model

    Args:
        model_path: Path to .mlpackage file
        input_shape: Shape of input tensor (e.g., (1, 3, 128, 128))
        num_iterations: Number of benchmark iterations
        warmup_iterations: Number of warmup iterations before benchmarking

    Returns:
        Dictionary with benchmark results
    """
    print(f"\nBenchmarking: {model_path.name}")
    print("="*60)

    # Load model
    print("Loading model...")
    model = ct.models.MLModel(str(model_path))

    # Get model info
    spec = model.get_spec()
    model_type = spec.WhichOneof('Type')

    # Get input/output names
    input_name = spec.description.input[0].name
    output_name = spec.description.output[0].name

    print(f"Model type: {model_type}")
    print(f"Input: {input_name} {input_shape}")
    print(f"Output: {output_name}")

    # Get model size
    model_size_mb = model_path.stat().st_size / 1024 / 1024
    print(f"Model size: {model_size_mb:.2f} MB")

    # Create random input
    input_array = np.random.randn(*input_shape).astype(np.float32)
    input_dict = {input_name: input_array}

    # Warmup
    print(f"\nWarming up ({warmup_iterations} iterations)...")
    for i in range(warmup_iterations):
        _ = model.predict(input_dict)
        print(f"  Warmup {i+1}/{warmup_iterations}", end='\r')
    print()

    # Benchmark
    print(f"Benchmarking ({num_iterations} iterations)...")
    times = []

    for i in range(num_iterations):
        start_time = time.perf_counter()
        output = model.predict(input_dict)
        end_time = time.perf_counter()

        iteration_time = (end_time - start_time) * 1000  # Convert to ms
        times.append(iteration_time)
        print(f"  Iteration {i+1}/{num_iterations}: {iteration_time:.2f} ms", end='\r')

    print()

    # Calculate statistics
    times = np.array(times)
    results = {
        'model_name': model_path.name,
        'model_size_mb': model_size_mb,
        'input_shape': input_shape,
        'num_iterations': num_iterations,
        'mean_time_ms': float(np.mean(times)),
        'std_time_ms': float(np.std(times)),
        'min_time_ms': float(np.min(times)),
        'max_time_ms': float(np.max(times)),
        'median_time_ms': float(np.median(times)),
        'p95_time_ms': float(np.percentile(times, 95)),
        'p99_time_ms': float(np.percentile(times, 99)),
    }

    # Print results
    print("\nResults:")
    print(f"  Mean time: {results['mean_time_ms']:.2f} ± {results['std_time_ms']:.2f} ms")
    print(f"  Median time: {results['median_time_ms']:.2f} ms")
    print(f"  Min time: {results['min_time_ms']:.2f} ms")
    print(f"  Max time: {results['max_time_ms']:.2f} ms")
    print(f"  95th percentile: {results['p95_time_ms']:.2f} ms")
    print(f"  99th percentile: {results['p99_time_ms']:.2f} ms")
    print(f"  Throughput: {1000 / results['mean_time_ms']:.2f} images/sec")

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark CoreML models")
    parser.add_argument("--model-dir", type=str, default="./coreml_models",
                        help="Directory containing CoreML models")
    parser.add_argument("--model", type=str, default=None,
                        help="Specific model to benchmark (e.g., 'net_complete.mlpackage')")
    parser.add_argument("--input-height", type=int, default=128,
                        help="Input image height")
    parser.add_argument("--input-width", type=int, default=128,
                        help="Input image width")
    parser.add_argument("--iterations", type=int, default=10,
                        help="Number of benchmark iterations")
    parser.add_argument("--warmup", type=int, default=3,
                        help="Number of warmup iterations")
    parser.add_argument("--output", type=str, default="benchmark_results.json",
                        help="Output JSON file for results")

    args = parser.parse_args()

    model_dir = Path(args.model_dir)

    if not model_dir.exists():
        print(f"Error: Model directory not found: {model_dir}")
        print("Please run convert_to_coreml.py first to generate CoreML models.")
        return

    # Find models to benchmark
    if args.model:
        models_to_benchmark = [model_dir / args.model]
        if not models_to_benchmark[0].exists():
            print(f"Error: Model not found: {models_to_benchmark[0]}")
            return
    else:
        # Benchmark all .mlpackage models in directory
        models_to_benchmark = list(model_dir.glob("*.mlpackage"))
        # Also check quantized directory
        quantized_dir = model_dir / "quantized"
        if quantized_dir.exists():
            models_to_benchmark.extend(list(quantized_dir.glob("*.mlpackage")))

    if not models_to_benchmark:
        print(f"No CoreML models found in {model_dir}")
        return

    print("="*60)
    print("CoreML Model Benchmark")
    print("="*60)
    print(f"Models directory: {model_dir}")
    print(f"Models to benchmark: {len(models_to_benchmark)}")
    print(f"Iterations: {args.iterations}")
    print(f"Warmup iterations: {args.warmup}")
    print("="*60)

    all_results = []

    for model_path in sorted(models_to_benchmark):
        # Determine input shape based on model name
        if "unet" in model_path.stem.lower() and "decoder" not in model_path.stem.lower():
            input_shape = (1, 16, args.input_height // 2, args.input_width // 2)
        elif "decoder" in model_path.stem.lower():
            input_shape = (1, 4, args.input_height // 2, args.input_width // 2)
        elif "no_preprocessing" in model_path.stem.lower():
            input_shape = (1, 12, args.input_height // 2, args.input_width // 2)
        else:
            input_shape = (1, 3, args.input_height, args.input_width)

        try:
            results = benchmark_model(
                model_path,
                input_shape,
                num_iterations=args.iterations,
                warmup_iterations=args.warmup
            )
            all_results.append(results)
        except Exception as e:
            print(f"\n⚠ Error benchmarking {model_path.name}: {e}")
            continue

    # Save results
    output_path = Path(args.output)
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "="*60)
    print("Benchmark Summary")
    print("="*60)

    # Sort by mean time
    all_results.sort(key=lambda x: x['mean_time_ms'])

    print(f"\n{'Model':<40} {'Size (MB)':<12} {'Mean Time (ms)':<18} {'Throughput (img/s)':<20}")
    print("-"*90)

    for result in all_results:
        model_name = result['model_name']
        if len(model_name) > 38:
            model_name = model_name[:35] + "..."

        throughput = 1000 / result['mean_time_ms']

        print(f"{model_name:<40} "
              f"{result['model_size_mb']:<12.2f} "
              f"{result['mean_time_ms']:<18.2f} "
              f"{throughput:<20.2f}")

    print("\n" + "="*60)
    print(f"Results saved to: {output_path}")
    print("="*60)

    print("\nNotes:")
    print("  - These benchmarks are run on CPU/GPU, not iOS Neural Engine")
    print("  - iOS performance may differ significantly")
    print("  - For accurate iOS benchmarks, test on physical devices")
    print("  - Neural Engine typically provides 2-10x speedup for optimized models")
    print("  - Consider testing quantized versions for better performance")


if __name__ == "__main__":
    main()
