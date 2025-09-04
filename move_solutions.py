#!/usr/bin/env python3
"""
Script to move CUDA kernel implementations to the end of files as comments
for practice purposes.
"""

import os
import re
import glob

def process_activation_kernel(file_path):
    """Process activation function kernel files (relu, gelu, sigmoid, etc.)"""
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Skip files that already have solutions moved
    if "// SOLUTIONS (COMMENTED OUT - FOR REFERENCE)" in content:
        print(f"Skipping {file_path} - already processed")
        return
    
    # Find all kernel implementations
    kernel_pattern = r'(__global__\s+void\s+\w+_kernel[^{]*\{[^}]*(?:\{[^}]*\}[^}]*)*\})'
    kernels = re.findall(kernel_pattern, content, re.MULTILINE | re.DOTALL)
    
    if not kernels:
        print(f"No kernels found in {file_path}")
        return
    
    # Replace kernel implementations with TODO stubs
    new_content = content
    solutions = []
    
    for kernel in kernels:
        # Extract kernel signature
        signature_match = re.search(r'(__global__\s+void\s+\w+_kernel[^{]*)', kernel)
        if signature_match:
            signature = signature_match.group(1)
            stub = f"{signature} {{\n  // TODO: Implement this kernel\n}}"
            new_content = new_content.replace(kernel, stub)
            solutions.append(kernel)
    
    # Add solutions section at the end before the closing brace
    pybind_match = re.search(r'(PYBIND11_MODULE\(.*?\{[^}]*\})', new_content, re.DOTALL)
    if pybind_match:
        pybind_section = pybind_match.group(1)
        
        solutions_comment = "\n\n// =====================================================\n"
        solutions_comment += "// SOLUTIONS (COMMENTED OUT - FOR REFERENCE)\n"
        solutions_comment += "// =====================================================\n\n/*\n"
        
        for solution in solutions:
            solutions_comment += solution + "\n\n"
        
        solutions_comment += "*/"
        
        new_pybind = pybind_section + solutions_comment
        new_content = new_content.replace(pybind_section, new_pybind)
    
    # Write back to file
    with open(file_path, 'w') as f:
        f.write(new_content)
    
    print(f"Processed {file_path} - moved {len(solutions)} kernels to comments")

def main():
    # Define directories to process
    kernel_dirs = [
        'elu', 'hardshrink', 'hardswish', 'layer-norm', 'rms-norm', 
        'rope', 'sgemv', 'hgemv', 'histogram', 'mat-transpose',
        'embedding', 'reduce', 'dot-product'
    ]
    
    base_path = "/home/reatank/MOCHA/LeetCUDA/kernels"
    
    for kernel_dir in kernel_dirs:
        cu_files = glob.glob(f"{base_path}/{kernel_dir}/*.cu")
        for cu_file in cu_files:
            try:
                process_activation_kernel(cu_file)
            except Exception as e:
                print(f"Error processing {cu_file}: {e}")

if __name__ == "__main__":
    main()
