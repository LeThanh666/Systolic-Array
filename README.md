# Systolic-Array

Source code for the SoC Project. 
This repository contains the Verilog HDL implementation of a Systolic Array architecture using FP16 (Half-Precision Floating-Point) arithmetic.

## Repository Structure

* **`axis_systolic_top.v`**: Top-level module, integrating AXI-Stream interfaces.
* **`systolic_16x16.v`**: The core 16x16 Systolic Array module.
* **`pe_os.v`**: Processing Element (PE) module.
* **`fp16_mul.v`**: Half-precision floating-point (FP16) multiplier.
* **`fp16_add_comb.v`**: Half-precision floating-point (FP16) combinational adder.

## Language
* Verilog HDL
