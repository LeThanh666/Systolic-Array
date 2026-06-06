//==============================================================================
// fp16_add_comb.v
// IEEE 754-2008 Half-Precision (FP16) Combinational Adder/Subtractor
//
// Latency     : 0 clock cycles (purely combinational)
// Usage       : Accumulator feedback path inside each systolic PE
// Rounding    : Truncation (for area/speed — full RNE adds ~2 LUT levels)
// Denormals   : Flushed to zero
//
// CRITICAL PATH WARNING:
//   This module sits in the timing-critical accumulator feedback loop.
//   Target: ≤ 6 ns combinational delay for 150 MHz system clock.
//   For higher frequencies, replace with fp16_add_pipe.v (3-stage) and
//   use an interleaved accumulator bank in pe_os.v.
//
// Operation   : result = a + b  (signed addition; a or b may be negative
//               via their sign bits, so this handles both add and subtract)
//==============================================================================
`timescale 1ns / 1ps

module fp16_add_comb (
    input  wire [15:0] a,
    input  wire [15:0] b,
    output wire [15:0] result
);

//------------------------------------------------------------------------------
// Unpack fields
//------------------------------------------------------------------------------
wire        sa = a[15];
wire [4:0]  ea = a[14:10];
wire [9:0]  fa = a[9:0];

wire        sb = b[15];
wire [4:0]  eb = b[14:10];
wire [9:0]  fb = b[9:0];

// Special case detection
wire a_nan  = (ea == 5'h1F) & (fa != 10'h0);
wire b_nan  = (eb == 5'h1F) & (fb != 10'h0);
wire a_inf  = (ea == 5'h1F) & (fa == 10'h0);
wire b_inf  = (eb == 5'h1F) & (fb == 10'h0);
wire a_zero = (ea == 5'h00);
wire b_zero = (eb == 5'h00);

//------------------------------------------------------------------------------
// Magnitude comparison — ensure |A| >= |B| for swap
//------------------------------------------------------------------------------
// Compare by (exponent, mantissa) as unsigned
wire [14:0] mag_a = a[14:0];
wire [14:0] mag_b = b[14:0];
wire        swap  = (mag_b > mag_a);  // swap so larger magnitude is "a"

// After potential swap
wire        s_l   = swap ? sb : sa;       // sign of larger
wire        s_s   = swap ? sa : sb;       // sign of smaller
wire [4:0]  e_l   = swap ? eb : ea;       // exp of larger
wire [4:0]  e_s   = swap ? ea : eb;       // exp of smaller
wire [9:0]  f_l   = swap ? fb : fa;       // frac of larger
wire [9:0]  f_s   = swap ? fa : fb;       // frac of smaller

//------------------------------------------------------------------------------
// Exponent difference → alignment shift amount (saturate at 11)
//------------------------------------------------------------------------------
wire [4:0]  ediff_raw = e_l - e_s;
// If e_l == 0, the "larger" is zero; if e_s == 0, smaller is denormal/zero
wire [4:0]  ediff     = (e_l == 5'h00) ? 5'h00 : ediff_raw;
wire [4:0]  shift     = (ediff > 5'd11) ? 5'd11 : ediff;  // max useful shift = 11

//------------------------------------------------------------------------------
// Build aligned mantissas (with implicit leading 1), 12-bit working width
//   Larger  : {1, f_l}     — no shift
//   Smaller : {1, f_s} >> shift  — right-aligned
//------------------------------------------------------------------------------
wire [11:0] mant_l = (e_l == 5'h00) ? 12'h000 : {1'b1, f_l, 1'b0};  // Q11
wire [11:0] mant_s_full = (e_s == 5'h00) ? 12'h000 : {1'b1, f_s, 1'b0};
wire [11:0] mant_s = mant_s_full >> shift;

//------------------------------------------------------------------------------
// Effective operation: add or subtract?
//------------------------------------------------------------------------------
wire eff_sub = s_l ^ s_s;  // different signs → subtraction

wire [12:0] mant_sum;
assign mant_sum = eff_sub
    ? ({1'b0, mant_l} - {1'b0, mant_s})   // subtract (result >= 0 because |a| >= |b|)
    : ({1'b0, mant_l} + {1'b0, mant_s});  // add

//------------------------------------------------------------------------------
// Normalize result
//   Addition  : mant_sum[12]=1 → overflow, shift right 1, exp+1
//   Subtraction : leading zeros → need left-shift, exp−n
//------------------------------------------------------------------------------
// Find leading zero count in mant_sum[11:0] (for subtraction path)
// Use a priority encoder up to 12 bits
wire [3:0] lzc;
wire [11:0] mant_norm_in = mant_sum[11:0];

// Priority encoder for leading-zero count (combinational)
assign lzc = (mant_norm_in[11]) ? 4'd0  :
             (mant_norm_in[10]) ? 4'd1  :
             (mant_norm_in[9])  ? 4'd2  :
             (mant_norm_in[8])  ? 4'd3  :
             (mant_norm_in[7])  ? 4'd4  :
             (mant_norm_in[6])  ? 4'd5  :
             (mant_norm_in[5])  ? 4'd6  :
             (mant_norm_in[4])  ? 4'd7  :
             (mant_norm_in[3])  ? 4'd8  :
             (mant_norm_in[2])  ? 4'd9  :
             (mant_norm_in[1])  ? 4'd10 :
             (mant_norm_in[0])  ? 4'd11 : 4'd12; // all zeros

// Addition overflow: mant_sum[12] = 1
wire add_ovf = mant_sum[12];

// Normalized mantissa and exponent adjustment
wire [12:0] mant_shifted = add_ovf ? mant_sum >> 1       // right-shift for overflow
                                   : mant_sum << lzc;    // left-shift for subtraction LZ

wire [9:0] mant_out = mant_shifted[10:1];  // extract 10-bit fraction (implicit 1 at bit 11)

// Exponent: start from e_l, adjust for normalization
wire signed [6:0] exp_adj_s  = add_ovf
    ? ($signed({2'b0, e_l}) + $signed(7'd1))
    : ($signed({2'b0, e_l}) - $signed({3'b0, lzc}));

wire [4:0] exp_out = exp_adj_s[4:0];

// Overflow / underflow
wire exp_ovf   = add_ovf && (e_l == 5'h1E);          // 30+1 = 31 → Inf
wire exp_uflow = exp_adj_s[6] | (exp_adj_s == 7'h00); // negative or zero
wire res_zero  = (mant_sum == 13'h000) | a_zero & b_zero;

//------------------------------------------------------------------------------
// Special case outputs
//------------------------------------------------------------------------------
// Inf ± Inf with same sign → Inf ; different sign → NaN
wire inf_conflict = a_inf & b_inf & (sa != sb);

wire [15:0] result_nan  = 16'h7E00;
wire [15:0] result_inf  = {s_l, 5'h1F, 10'h000};
wire [15:0] result_zero = 16'h0000;
wire [15:0] result_norm = {s_l, exp_out, mant_out};

assign result = (a_nan | b_nan | inf_conflict) ? result_nan  :
                (a_inf | b_inf)                ? result_inf  :
                (res_zero | exp_uflow)         ? result_zero :
                exp_ovf                        ? result_inf  :
                                                 result_norm;

endmodule
