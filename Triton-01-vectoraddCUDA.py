"""
Vector Addition
===============
# To understand this top down:
# I would start reading at the line marked below:
# START_READING BELOW
# Then read the add function and its comments.
# Followed by reading the add_kernel function.

# The comments where added using ClaudAi, Sonnet 4.

In this tutorial, you will write a simple vector addition using Triton.

In doing so, you will learn about:

* The basic programming model of Triton.

* The `triton.jit` decorator, which is used to define Triton kernels.

* The best practices for validating and benchmarking your custom ops against native reference implementations.

"""

# %%
# Compute Kernel
# --------------
import datetime

import torch

import triton
import triton.language as tl

print("Start:", datetime.datetime.now())

#DEVICE = triton.runtime.driver.active.get_active_torch_device()
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


# If you are not famiiar with python @ decoraters read about them first.
# Basically the take the funcion and extend it by pre and post processing
# and other functions. Makes some stuff look like magic. I hate magic in code.
# Google "why are python decorators a dumb idea" to see why.


# The parameters where prepared by this line:
# add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
# in the add function and "many" copies of this add_kernel function are launched.
# Each with a different block.
# 

@triton.jit
def add_kernel(x_ptr,  # *Pointer* to first input vector.
               y_ptr,  # *Pointer* to second input vector.
               output_ptr,  # *Pointer* to output vector.
               n_elements,  # Size of the vector.
               BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
               # NOTE: `constexpr` so it can be used as a shape value.
               ):
    # Claud/AI
    # Multiple programs: When you launch the kernel with add_kernel[grid], 
    #  many copies of the same function run simultaneously on different GPU cores.
    # Processing different data: Each program instance needs to work on a different 
    #  portion of the input vectors to avoid overlap.
    # Identify which program: Each running instance needs to know "which one am I?" 
    #  so it can calculate which data chunk to process.
    
    pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    # Gets the unique identifier (0, 1, 2, 3, ...) for this particular program instance. 
    # This ID determines which portion of the data this instance will handle.

    # So if 97 programs are running:

    # Program with pid=0 handles elements 0-1023
    # Program with pid=1 handles elements 1024-2047
    # Program with pid=2 handles elements 2048-3071
    # etc.

    # This program will process inputs that are offset from the initial data.
    # For instance, if you had a vector of length 256 and block_size of 64, the programs
    # would each access the elements [0:64, 64:128, 128:192, 192:256].
    # Note that offsets is a list of pointers:
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    
    # Create a mask to guard memory operations against out-of-bounds accesses.
    
    mask = offsets < n_elements
    # Load x and y from DRAM, masking out any extra elements in case the input is not a
    # multiple of the block size.

    # The vectors are already on the GPU (in GPU DRAM). 
    # These lines load specific chunks of data from GPU memory into GPU compute
    # registers (faster GPU registers/cache) where the actual arithmetic can happen.
    # The mask ensures we don't read beyond the vector boundaries.
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    # Write x + y back to DRAM.
    tl.store(output_ptr + offsets, output, mask=mask)


# %%
# Let's also declare a helper function to (1) allocate the `z` tensor
# and (2) enqueue the above kernel with appropriate grid/block sizes:

#  Function signature taking two PyTorch tensors as input.
def add(x: torch.Tensor, y: torch.Tensor):
    # Claud/AI
    # Creates an uninitialized tensor with the same shape, dtype, and device as x.
    # This preallocates memory for the functions result.
    output = torch.empty_like(x)
   
    #Runtime check ensuring all tensors are on the same GPU device. 
    #Program crashes if any tensor is on CPU or wrong GPU.
    assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE

    #Gets the total number of elements in the output tensor (same as input tensors).
    n_elements = output.numel()

    # Claud/AI
    #SPMD stands for "Single Program, Multiple Data".
    # It's a parallel programming model where:
    # Single Program: All processing units run the same code/kernel
    # Multiple Data: Each processing unit operates on different pieces of data
    
    #In this Triton example:
    #The same add_kernel function runs on multiple GPU cores simultaneously
    #Each instance (program) gets a different program_id
    #Each program processes a different chunk of the input vectors

    #So if you have a vector of 1000 elements and BLOCK_SIZE of 256:

    #Program 0 processes elements 0-255
    #Program 1 processes elements 256-511
    #Program 2 processes elements 512-767
    #Program 3 processes elements 768-999

    #All programs run the identical kernel code, but each works on its own data slice based on its program ID.
    
    # The SPMD launch grid denotes the number of kernel instances that run in parallel.
    # It is analogous to CUDA launch grids. It can be either Tuple[int], or Callable(metaparameters) -> Tuple[int].
    # In this case, we use a 1D grid where the size is the number of blocks:

    # Calud/AI:
    #Defines a lambda function that calculates the grid size. 
    #triton.cdiv does ceiling division - it determines how many 
    #program instances are needed. The comma creates a 1-tuple for 1D grid.
    
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )

    # NOTE:
    #  - Each torch.tensor object is implicitly converted into a pointer to its first element.
    #  - `triton.jit`'ed functions can be indexed with a launch grid to obtain a callable GPU kernel.
    #  - Don't forget to pass meta-parameters as keywords arguments.

    # Calaud/AI:
    # Launches the kernel with the calculated grid size. 
    # The [grid] syntax tells Triton how many parallel programs to run. 
    # BLOCK_SIZE=1024 sets the compile-time constant.

    # Eleborated:
    # The [grid] syntax: This is Triton's way of launching kernels. 
    # When you write add_kernel[grid], you're telling Triton to run multiple instances of the add_kernel function in parallel.

    # Grid size calculation: The grid lambda calculates how many program instances to run:

    # If you have 98,432 elements and BLOCK_SIZE=1024
    # triton.cdiv(98432, 1024) = ceiling(96.125) = 97 programs
    # So 97 parallel instances of add_kernel will run

    # Program distribution:

    # Program 0 handles elements 0-1023
    # Program 1 handles elements 1024-2047
    # ...
    # Program 96 handles elements 98304-98431 (the last 128 elements)

    # BLOCK_SIZE=1024: This is a meta-parameter that gets baked into the compiled kernel code. 
    # Since it's marked tl.constexpr, the compiler can optimize the kernel knowing this value at compile time.
    
    # So add_kernel[grid](...) means: "Run 97 copies of this kernel in parallel, 
    # each processing 1024 elements, with these specific arguments."
    
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    # # There's an error in the original comment that was:
    # We return a handle to z but, since `torch.cuda.synchronize()` hasn't been called, the kernel is still
    # running asynchronously at this point.

    # - it should say "handle to output", not "z".
    # "Handle" meaning:
    # A "handle" is a reference to a tensor object. When you return output, 
    # you're returning a PyTorch tensor object that points to GPU memory where the result will be stored.
    # Asynchronous execution:

    # GPU kernels run asynchronously - the CPU doesn't wait for them to finish
    # return output happens immediately, even though the kernel might still be computing
    # The tensor object exists, but the data might not be ready yet

    # When data becomes available:

    # If you try to use the tensor (print it, copy to CPU, etc.), PyTorch automatically waits
    # Or you can explicitly call torch.cuda.synchronize() to wait for all GPU operations to complete

    # So you get the tensor "handle" immediately, but the actual computation happens in 
    # the background.
    # The GPU/CUDA handle the syncronization for Triton!!
    # So output is not valid till all blocks are done.
    return output


#######################################################
# START_READING HERE
#######################################################
# %%
# We use the above function add which calls add_kernel
# to compute the element-wise sum of two
# `torch.tensor` objects and test its correctness:

# Sets the random number generator seed to 0. 
# This ensures reproducible results - the same random numbers 
# will be generated each time you run the code.

#For torch.manual_seed(0), the seed can be any integer (0, 42, 12345, etc.).
#Short list of PyTorch random generators:
#    torch.manual_seed(n) - CPU random number generator
#    torch.cuda.manual_seed(n) - Current GPU device
#    torch.cuda.manual_seed_all(n) - All GPU devices
#    numpy.random.seed(n) - NumPy's random generator
#    random.seed(n) - Python's built-in random module

#For reproducible results across CPU and GPU, you typically need to set multiple seeds:
#torch.manual_seed(0)
#torch.cuda.manual_seed_all(0)
#numpy.random.seed(0)
#torch.manual_seed(0)

torch.manual_seed(0)

# Sets the vector size to 98,432 elements. 
# This specific number tests edge cases since it's not a perfect multiple of common block sizes.
size = 98432

# Create a tensors x and y with 98,432 random values 
# between 0 and 1, stored on the GPU device.
x = torch.rand(size, device=DEVICE)
y = torch.rand(size, device=DEVICE)

# Performs vector addition using PyTorch's built-in operator. 
# This is the reference implementation.
output_torch = x + y

# Performs the same vector addition using the custom Triton kernel we defined earlier.
output_triton = add(x, y)

# Print the results of the using the torch and the tritton implementations.
print(output_torch)
print(output_triton)

# Compare the output to se nothing funny is happening.
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')


print()
print("We finished", datetime.datetime.now())
