//==============================================================================
// systolic_16x16.v
// 16×16 Output-Stationary Systolic Array for FP16 Matrix Multiplication
//
// Computes: C[16×16] += A[16×K] × B[K×16]   (one tile at a time)
//
// Dataflow (Output Stationary):
//   - A data  : streams horizontally (left → right), row-wise
//   - B data  : streams vertically   (top → bottom), column-wise
//   - C[i][j] : stays in PE[i][j], accumulates A[i][k]×B[k][j] for all k
//
// Input Skewing:
//   To align A[i][k] and B[k][j] at PE[i][j] for the same k, inputs are
//   skewed using programmable delay shift registers:
//     - Row  i of A is delayed  i  cycles  (i  = 0..15)
//     - Col  j of B is delayed  j  cycles  (j  = 0..15)
//   Therefore PE[i][j] receives A[i][k] and B[k][j] at cycle k+i+j.
//
// Interface:
//   a_cols_in [N-1:0][15:0]  — one FP16 per row, for current k
//   b_rows_in [N-1:0][15:0]  — one FP16 per col, for current k
//   (Presented every cycle; skewing applied internally)
//
// Draining:
//   When drain_row[i] is asserted, all PEs in row i latch their acc and
//   output it on result_row_i[0..15].  Drain row-by-row (one row per cycle).
//
// Control:
//   accumulate  — global enable for all PEs (high during K compute cycles)
//   acc_clear   — synchronous clear of ALL accumulators (before new tile)
//   drain_row[15:0] — one-hot: which row to drain this cycle
//
// Parameters:
//   N = 16  (fixed for this implementation; change for other sizes)
//==============================================================================
`timescale 1ns / 1ps

module systolic_16x16 #(
    parameter N = 16   // Array dimension\
) (
    input  wire        clk,
    input  wire        rst_n,

    // Control
    input  wire        accumulate,
    input  wire        acc_clear,
    input  wire [N-1:0] drain_row,      // one-hot drain selector

    // A inputs: a_in[i] = A[i][k] for i=0..N-1 (one value per row per cycle)
    input  wire [N*16-1:0] a_cols_in,   // packed: {A[15][k],...,A[0][k]}

    // B inputs: b_in[j] = B[k][j] for j=0..N-1 (one value per col per cycle)
    input  wire [N*16-1:0] b_rows_in,   // packed: {B[k][15],...,B[k][0]}

    // C outputs: one row of C at a time (selected by drain_row)
    output wire [N*16-1:0] c_row_out,   // packed: {C[i][15],...,C[i][0]}
    output wire            c_row_valid  // high for 1 cycle after drain_row
);

//------------------------------------------------------------------------------
// Input skew delay shift registers
//   a_skew[i][15:0] : A input for row i, delayed by i cycles
//   b_skew[j][15:0] : B input for col j, delayed by j cycles
//
// Implementation: SRL32 on UltraScale+ maps efficiently to SRL16E/SRL32E
// Each shift register has depth i (for A rows) or j (for B cols), 0..15.
//------------------------------------------------------------------------------
wire [15:0] a_raw [0:N-1];  // Unpacked raw A inputs
wire [15:0] b_raw [0:N-1];  // Unpacked raw B inputs
wire [15:0] a_skew[0:N-1];  // Skew-delayed A
wire [15:0] b_skew[0:N-1];  // Skew-delayed B

genvar ii;
generate
    for (ii = 0; ii < N; ii = ii + 1) begin : unpack
        assign a_raw[ii] = a_cols_in[ii*16 +: 16];
        assign b_raw[ii] = b_rows_in[ii*16 +: 16];
    end
endgenerate

// Skew delay shift registers
// Row i: A delayed by i cycles; Col j: B delayed by j cycles
// depth=0 → wire through; depth>0 → shift register
generate
    for (ii = 0; ii < N; ii = ii + 1) begin : skew_gen
        if (ii == 0) begin : no_delay
            assign a_skew[ii] = a_raw[ii];
            assign b_skew[ii] = b_raw[ii];
        end else begin : delay_chain
            // A row ii: ii-stage delay shift register (16-bit wide)
            reg [15:0] a_sr [0:ii-1];
            reg [15:0] b_sr [0:ii-1];
            integer jj;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    for (jj = 0; jj < ii; jj = jj + 1) begin
                        a_sr[jj] <= 16'h0000;
                        b_sr[jj] <= 16'h0000;
                    end
                end else begin
                    a_sr[0] <= a_raw[ii];
                    b_sr[0] <= b_raw[ii];
                    for (jj = 1; jj < ii; jj = jj + 1) begin
                        a_sr[jj] <= a_sr[jj-1];
                        b_sr[jj] <= b_sr[jj-1];
                    end
                end
            end
            assign a_skew[ii] = a_sr[ii-1];
            assign b_skew[ii] = b_sr[ii-1];
        end
    end
endgenerate

//------------------------------------------------------------------------------
// 16×16 PE Array
//   pe_a_wire[i][j] : A wire entering PE[i][j] from left
//   pe_b_wire[i][j] : B wire entering PE[i][j] from top
//   pe_a_out[i][j]  : A output of PE[i][j] (to PE[i][j+1])
//   pe_b_out[i][j]  : B output of PE[i][j] (to PE[i+1][j])
//   pe_result[i][j] : FP16 result when drained
//   pe_rvalid[i][j] : result valid strobe
//------------------------------------------------------------------------------
wire [15:0] pe_a_in [0:N-1][0:N-1];
wire [15:0] pe_b_in [0:N-1][0:N-1];
wire [15:0] pe_a_out[0:N-1][0:N-1];
wire [15:0] pe_b_out[0:N-1][0:N-1];
wire [15:0] pe_result[0:N-1][0:N-1];
wire        pe_rvalid[0:N-1][0:N-1];

genvar row, col;
generate
    for (row = 0; row < N; row = row + 1) begin : pe_row
        for (col = 0; col < N; col = col + 1) begin : pe_col

            // A input: first column gets skewed input; others get from left PE
            assign pe_a_in[row][col] = (col == 0) ? a_skew[row]
                                                   : pe_a_out[row][col-1];
            // B input: first row gets skewed input; others get from above PE
            assign pe_b_in[row][col] = (row == 0) ? b_skew[col]
                                                   : pe_b_out[row-1][col];

            pe_os u_pe (
                .clk          (clk),
                .rst_n        (rst_n),
                .accumulate   (accumulate),
                .acc_clear    (acc_clear),
                .drain        (drain_row[row]),
                .a_in         (pe_a_in [row][col]),
                .b_in         (pe_b_in [row][col]),
                .a_out        (pe_a_out[row][col]),
                .b_out        (pe_b_out[row][col]),
                .result_out   (pe_result[row][col]),
                .result_valid (pe_rvalid[row][col])
            );
        end
    end
endgenerate

//------------------------------------------------------------------------------
// Output mux — collect drained row results
//   All PEs in same row are drained simultaneously (drain_row[i] = 1)
//   result_valid is the OR of all pe_rvalid in that row (they all pulse together)
//------------------------------------------------------------------------------
// Build output bus from the N columns of the currently-drained row
// Since drain_row is one-hot, we OR-reduce over rows
wire [N*16-1:0] c_row_muxed;
wire            c_valid_muxed;

genvar cc;
generate
    for (cc = 0; cc < N; cc = cc + 1) begin : c_out_pack
        // For each column cc, OR across all rows (only one is active per drain)
        wire [15:0] col_result;
        genvar rr;
        for (rr = 0; rr < N; rr = rr + 1) begin : col_or
            // Use AND-OR mux: result[rr][cc] when drain_row[rr]
            // Since drain_row is one-hot, OR is safe
        end
        // Simpler: use a 16-input mux using the drain_row one-hot signal
        // Synthesizes to LUT6 tree
        reg [15:0] col_result_r;
        integer    rr_i;
        always @(*) begin
            col_result_r = 16'h0000;
            for (rr_i = 0; rr_i < N; rr_i = rr_i + 1) begin
                if (drain_row[rr_i])
                    col_result_r = pe_result[rr_i][cc];
            end
        end
        assign c_row_muxed[cc*16 +: 16] = col_result_r;
    end
endgenerate

// c_row_valid: any PE in any row asserts result_valid when its drain_row was high
// All PEs in the drained row assert simultaneously
assign c_valid_muxed = pe_rvalid[0][0] | pe_rvalid[1][0] | pe_rvalid[2][0]  |
                       pe_rvalid[3][0] | pe_rvalid[4][0] | pe_rvalid[5][0]  |
                       pe_rvalid[6][0] | pe_rvalid[7][0] | pe_rvalid[8][0]  |
                       pe_rvalid[9][0] | pe_rvalid[10][0]| pe_rvalid[11][0] |
                       pe_rvalid[12][0]| pe_rvalid[13][0]| pe_rvalid[14][0] |
                       pe_rvalid[15][0];

assign c_row_out   = c_row_muxed;
assign c_row_valid = c_valid_muxed;

endmodule
