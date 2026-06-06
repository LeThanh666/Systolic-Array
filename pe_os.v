//==============================================================================
// pe_os.v
// Output-Stationary Processing Element (PE)
//
// Dataflow   : Output Stationary
//              - Partial sum (output C[i][j]) stays in this PE
//              - A data flows LEFT → RIGHT  (a_in → a_out, 1-cycle registered)
//              - B data flows TOP  → BOTTOM (b_in → b_out, 1-cycle registered)
//
// Operation  : acc += a_in * b_in   (when accumulate = 1)
//              result_out = acc      (when drain = 1)
//
// Arithmetic pipeline inside PE:
//   Cycle 0      : a_in, b_in latched → enters fp16_mul stage 1
//   Cycle 1,2    : fp16_mul stages 2,3
//   Cycle 3      : multiply result available → combinationally added to acc
//                  → acc register updated at posedge
//   ∴ Accumulation latency = 3 cycles from input to effect on acc
//
// Ports:
//   clk, rst_n          — clock / active-low async reset
//   accumulate          — high when this PE should be processing data
//   drain               — pulse high to latch acc into result_out (1 cycle)
//   acc_clear           — synchronous clear of accumulator (before each tile)
//   a_in  [15:0]        — FP16 activation from left neighbour / input skew
//   b_in  [15:0]        — FP16 weight from top neighbour / input skew
//   a_out [15:0]        — registered a_in (to right neighbour)
//   b_out [15:0]        — registered b_in (to bottom neighbour)
//   result_out [15:0]   — accumulated FP16 result (valid while drain=1)
//   result_valid        — pulses 1 cycle after drain
//==============================================================================
`timescale 1ns / 1ps

module pe_os (
    input  wire        clk,
    input  wire        rst_n,

    // Control
    input  wire        accumulate,   // Enable accumulation
    input  wire        acc_clear,    // Sync clear of accumulator
    input  wire        drain,        // Capture acc to output register

    // Data inputs (from left and above)
    input  wire [15:0] a_in,         // FP16 activation
    input  wire [15:0] b_in,         // FP16 weight

    // Data outputs (to right and below)
    output reg  [15:0] a_out,
    output reg  [15:0] b_out,

    // Result
    output reg  [15:0] result_out,
    output reg         result_valid
);

//------------------------------------------------------------------------------
// Pass-through registers (systolic data movement)
//   a_in registered to a_out : data flows left → right in 1 cycle
//   b_in registered to b_out : data flows top  → bottom in 1 cycle
//------------------------------------------------------------------------------
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        a_out <= 16'h0000;
        b_out <= 16'h0000;
    end else begin
        a_out <= a_in;
        b_out <= b_in;
    end
end

//------------------------------------------------------------------------------
// FP16 Multiplier instance (3-cycle pipeline)
//------------------------------------------------------------------------------
wire        mul_valid_in  = accumulate;
wire        mul_valid_out;
wire [15:0] mul_result;

fp16_mul u_mul (
    .clk       (clk),
    .rst_n     (rst_n),
    .valid_in  (mul_valid_in),
    .a         (a_in),
    .b         (b_in),
    .valid_out (mul_valid_out),
    .result    (mul_result)
);

//------------------------------------------------------------------------------
// Accumulator
//   acc_reg  : holds running sum C[i][j]
//   acc_next : combinational: acc_reg + mul_result  (via fp16_add_comb)
//   Updated on every cycle that mul_valid_out = 1
//------------------------------------------------------------------------------
reg  [15:0] acc_reg;
wire [15:0] acc_next;

fp16_add_comb u_acc_add (
    .a      (acc_reg),
    .b      (mul_result),
    .result (acc_next)
);

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        acc_reg <= 16'h0000;
    end else if (acc_clear) begin
        acc_reg <= 16'h0000;                // Clear for new tile
    end else if (mul_valid_out) begin
        acc_reg <= acc_next;                // Accumulate product
    end
end

//------------------------------------------------------------------------------
// Drain : latch accumulator into output register
//   result_valid pulses 1 cycle after drain
//------------------------------------------------------------------------------
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        result_out   <= 16'h0000;
        result_valid <= 1'b0;
    end else begin
        result_valid <= drain;
        if (drain)
            result_out <= acc_reg;
    end
end

endmodule
