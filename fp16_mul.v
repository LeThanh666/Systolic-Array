//==============================================================================
// fp16_mul.v
// IEEE 754-2008 Half-Precision (FP16) Pipelined Multiplier
//
// Pipeline Latency : 3 clock cycles
// Supported cases  : Normal, Zero, Infinity, NaN
// Denormals        : Flushed-to-zero (DAZ/FTZ) for area savings
// Rounding mode    : Round-to-Nearest-Even (RNE)
// Target           : Xilinx UltraScale+ (KV260), DSP48E2-friendly
//
// FP16 format (IEEE 754):
//   [15]    : sign
//   [14:10] : exponent  (5 bits, bias = 15)
//   [9:0]   : mantissa fraction (10 bits, implicit leading 1 for normals)
//
// Pipeline stages:
//   Stage 1 (S1) : Decode fields, detect special cases, register
//   Stage 2 (S2) : Multiply mantissas (DSP48E2), compute raw exponent
//   Stage 3 (S3) : Normalize, round, pack result
//
// valid_in  -- pulse high for 1 cycle when a/b are valid
// valid_out -- pulses 3 cycles after valid_in
//==============================================================================
`timescale 1ns / 1ps

module fp16_mul (
    input  wire        clk,
    input  wire        rst_n,

    // Input
    input  wire        valid_in,
    input  wire [15:0] a,          // FP16 operand A
    input  wire [15:0] b,          // FP16 operand B

    // Output (3-cycle latency)
    output wire        valid_out,
    output reg  [15:0] result
);

//------------------------------------------------------------------------------
// Local parameters
//------------------------------------------------------------------------------
localparam EXP_BIAS = 5'd15;
localparam EXP_INF  = 5'h1F;
localparam QNaN     = 16'h7E00;   // Quiet NaN

//------------------------------------------------------------------------------
// Unpack input fields (combinational, no register)
//------------------------------------------------------------------------------
wire        sa  = a[15];
wire [4:0]  ea  = a[14:10];
wire [9:0]  fa  = a[9:0];

wire        sb  = b[15];
wire [4:0]  eb  = b[14:10];
wire [9:0]  fb  = b[9:0];

// Special case flags (combinational)
wire a_zero = (ea == 5'h00);
wire b_zero = (eb == 5'h00);
wire a_inf  = (ea == EXP_INF) && (fa == 10'h0);
wire b_inf  = (eb == EXP_INF) && (fb == 10'h0);
wire a_nan  = (ea == EXP_INF) && (fa != 10'h0);
wire b_nan  = (eb == EXP_INF) && (fb != 10'h0);

//==============================================================================
// STAGE 1 : Decode & pre-compute
//==============================================================================
reg        s1_vld;
reg        s1_sign;
reg [8:0]  s1_esum;     // ea + eb, 9-bit (range 0..60)
reg [10:0] s1_ma;       // {1, fa} — implicit leading 1 (DAZ: denorm → 0)
reg [10:0] s1_mb;       // {1, fb}
reg        s1_nan;
reg        s1_inf;
reg        s1_zero;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        s1_vld  <= 1'b0;
        s1_nan  <= 1'b0;
        s1_inf  <= 1'b0;
        s1_zero <= 1'b0;
    end else begin
        s1_vld  <= valid_in;
        s1_sign <= sa ^ sb;
        s1_esum <= {4'b0, ea} + {4'b0, eb};  // unsigned 9-bit sum

        // Mantissas with implicit leading 1 (denormals flushed → ma/mb = 0)
        s1_ma   <= {1'b1, fa};
        s1_mb   <= {1'b1, fb};

        // Propagate NaN / Inf / Zero flags
        s1_nan  <= a_nan | b_nan
                 | (a_zero & b_inf)   // 0 × Inf = NaN
                 | (a_inf  & b_zero); // Inf × 0 = NaN

        s1_inf  <= (a_inf | b_inf)
                 & ~a_nan & ~b_nan
                 & ~a_zero & ~b_zero;

        s1_zero <= (a_zero | b_zero) & ~a_nan & ~b_nan;
    end
end

//==============================================================================
// STAGE 2 : Mantissa multiply + raw exponent
//==============================================================================
// Biased result exponent (before normalization):
//   biased_exp = ea + eb - BIAS
//   Using signed 9-bit: range = 0..60 − 15 = −15..45
//   Represented as 2's complement in 9-bit: −15 → 9'h1F1
reg        s2_vld;
reg        s2_sign;
reg signed [9:0]  s2_exp_raw;  // signed, 10-bit for safety
reg [21:0] s2_prod;             // 11×11 = 22-bit product (DSP48E2 inferred)
reg        s2_nan;
reg        s2_inf;
reg        s2_zero;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        s2_vld  <= 1'b0;
        s2_nan  <= 1'b0;
        s2_inf  <= 1'b0;
        s2_zero <= 1'b0;
    end else begin
        s2_vld     <= s1_vld;
        s2_sign    <= s1_sign;
        // Biased exponent: (ea+eb) − 15  (signed arithmetic)
        s2_exp_raw <= $signed({1'b0, s1_esum}) - $signed(10'd15);
        // 11×11 unsigned multiply → 22-bit product
        // Xilinx tools will map this to a single DSP48E2 (18×27 mode)
        s2_prod    <= s1_ma * s1_mb;
        s2_nan     <= s1_nan;
        s2_inf     <= s1_inf;
        s2_zero    <= s1_zero;
    end
end

//==============================================================================
// STAGE 3 : Normalize, round (RNE), pack
//==============================================================================
// Product interpretation:
//   s2_prod = (1 + fa/1024) × (1 + fb/1024) × 2^20   (integer value)
//   Actual value = s2_prod / 2^20
//
//   If s2_prod[21] = 1  → result in [2.0, 4.0)  → need 1 right-shift, exp+1
//   If s2_prod[21] = 0  → result in [1.0, 2.0)  → no shift needed
//
// After normalization, mantissa fraction is 10 bits (implicit 1 removed).

wire norm = s2_prod[21];   // Extra normalization shift needed

// Select mantissa fraction bits and round/sticky bits
wire [9:0] mant_sel  = norm ? s2_prod[20:11] : s2_prod[19:10];
wire       rnd_bit   = norm ? s2_prod[10]    : s2_prod[9];
wire       sty_bits  = norm ? |s2_prod[9:0]  : |s2_prod[8:0];

// Round-to-Nearest-Even (IEEE 754 default)
//   round_up when: rnd=1 AND (sticky=1 OR LSB=1)
wire round_up = rnd_bit & (sty_bits | mant_sel[0]);

// Add round bit to mantissa (may cause mantissa overflow → carry)
wire [10:0] mant_rounded = {1'b0, mant_sel} + {10'b0, round_up};
wire        mant_carry   = mant_rounded[10];  // 1.111...1 + 1 → 10.000...0

// Adjust exponent:
//   +norm   (0 or 1) for normalization shift
//   +carry  (0 or 1) for rounding overflow
wire signed [9:0] exp_adj = s2_exp_raw
                           + $signed({9'b0, norm})
                           + $signed({9'b0, mant_carry});

// Final mantissa: if carry, mantissa wraps to 0 and exponent was already incremented
wire [9:0] mant_out = mant_carry ? 10'h000 : mant_rounded[9:0];

// Overflow/underflow detection (compare against FP16 valid exponent range [1..30])
wire res_ovf   = (exp_adj >= $signed(10'd31));  // → ±Infinity
wire res_uflow = (exp_adj <= $signed(10'd0));   // → ±Zero  (flush denormals)

// Pack result
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        result <= 16'h0000;
    end else begin
        if (s2_nan) begin
            result <= QNaN;                              // Quiet NaN
        end else if (s2_inf | res_ovf) begin
            result <= {s2_sign, EXP_INF, 10'h000};      // ±Infinity
        end else if (s2_zero | res_uflow) begin
            result <= {s2_sign, 15'h0};                  // ±Zero
        end else begin
            result <= {s2_sign, exp_adj[4:0], mant_out};
        end
    end
end

//------------------------------------------------------------------------------
// Valid pipeline : 3-stage shift register
//------------------------------------------------------------------------------
reg [2:0] vld_sr;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) vld_sr <= 3'b000;
    else        vld_sr <= {vld_sr[1:0], valid_in};
end
assign valid_out = vld_sr[2];

endmodule
