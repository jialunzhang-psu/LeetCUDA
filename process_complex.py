#!/usr/bin/env python3
"""
Script to process complex kernel files like softmax.
"""

import os
import re

def process_complex_kernel(file_path):
    """Process complex kernel files with more sophisticated patterns"""
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Skip files that already have solutions moved
    if "// SOLUTIONS (COMMENTED OUT - FOR REFERENCE)" in content:
        print(f"Skipping {file_path} - already processed")
        return
    
    # Find all kernel implementations using more flexible pattern
    # This pattern looks for __global__ functions
    kernel_pattern = r'(__global__[^{]*\{(?:[^{}]|{(?:[^{}]|{[^{}]*})*})*\})'
    kernels = re.findall(kernel_pattern, content, re.MULTILINE | re.DOTALL)
    
    if not kernels:
        print(f"No kernels found in {file_path}")
        return
    
    # Filter only actual kernel functions (not device functions)
    actual_kernels = []
    for kernel in kernels:
        # Include kernels that have common kernel patterns
        if ('_kernel' in kernel or 'sgemm' in kernel or 'softmax' in kernel or 
            'nms' in kernel or 'relu' in kernel or 'elementwise' in kernel):
            actual_kernels.append(kernel)
    
    if not actual_kernels:
        print(f"No actual kernels found in {file_path}")
        return
    
    # Replace kernel implementations with TODO stubs
    new_content = content
    solutions = []
    
    for kernel in actual_kernels:
        # Extract kernel signature
        signature_match = re.search(r'(__global__[^{]*)', kernel)
        if signature_match:
            signature = signature_match.group(1).strip()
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
    files_to_process = [
        "/home/reatank/MOCHA/LeetCUDA/kernels/sgemm/sgemm.cu",
        "/home/reatank/MOCHA/LeetCUDA/kernels/sgemm/sgemm_async.cu",
        "/home/reatank/MOCHA/LeetCUDA/kernels/nms/nms.cu",
    ]
    
    for file_path in files_to_process:
        if os.path.exists(file_path):
            try:
                process_complex_kernel(file_path)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
        else:
            print(f"File not found: {file_path}")

if __name__ == "__main__":
    main()
