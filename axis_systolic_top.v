//==============================================================================
// axis_systolic_top.v
// AXI4-Stream Wrapper for 16x16 FP16 Output-Stationary Systolic Array
//
// Fixed version for simulation + Block Design integration
//
// Notes:
//   - A stream and B stream are consumed together.
//   - C stream outputs 16 rows, each row is 256 bits = 16 FP16 values.
//   - Designed to be used as internal PL module with DMA/FIFO, not as FPGA top.
//==============================================================================

`timescale 1ns / 1ps

module axis_systolic_top #(
    parameter N        = 16,
    parameter MUL_PIPE = 3,
    parameter MAX_K    = 1024
) (
    input  wire        aclk,
    input  wire        aresetn,

    //--------------------------------------------------------------------------
    // Slave AXI4-Stream: Matrix A
    // One beat = 16 FP16 values = 256 bits
    //--------------------------------------------------------------------------
    input  wire [N*16-1:0] s_axis_a_tdata,
    input  wire            s_axis_a_tvalid,
    input  wire            s_axis_a_tlast,
    output wire            s_axis_a_tready,

    //--------------------------------------------------------------------------
    // Slave AXI4-Stream: Matrix B
    // One beat = 16 FP16 values = 256 bits
    //--------------------------------------------------------------------------
    input  wire [N*16-1:0] s_axis_b_tdata,
    input  wire            s_axis_b_tvalid,
    input  wire            s_axis_b_tlast,
    output wire            s_axis_b_tready,

    //--------------------------------------------------------------------------
    // Master AXI4-Stream: Matrix C
    // One beat = one output row = 16 FP16 values = 256 bits
    //--------------------------------------------------------------------------
    output wire [N*16-1:0] m_axis_c_tdata,
    output wire            m_axis_c_tvalid,
    output wire            m_axis_c_tlast,
    input  wire            m_axis_c_tready
);

//------------------------------------------------------------------------------
// Local parameters
//------------------------------------------------------------------------------
localparam integer ARRAY_FLUSH_CYCLES = (N - 1) + (N - 1);  // 30 cycles for 16x16
localparam integer MUL_FLUSH_CYCLES   = MUL_PIPE + 2;       // safe wait

localparam [2:0]
    S_IDLE        = 3'd0,
    S_CLEAR       = 3'd1,
    S_COMPUTE     = 3'd2,
    S_ARRAY_FLUSH = 3'd3,
    S_MUL_FLUSH   = 3'd4,
    S_DRAIN_REQ   = 3'd5,
    S_DRAIN_CAP   = 3'd6,
    S_OUTPUT      = 3'd7;

//------------------------------------------------------------------------------
// Registers
//------------------------------------------------------------------------------
reg [2:0] state;
reg [2:0] state_nxt;

reg [$clog2(MAX_K)-1:0] k_cnt;
reg [7:0] flush_cnt;
reg [4:0] drain_cnt;
reg [4:0] out_cnt;

reg [N*16-1:0] result_buf [0:N-1];

//------------------------------------------------------------------------------
// AXI input handshake
//
// Important:
//   A and B must be accepted together.
//   This prevents DMA A and DMA B from becoming misaligned.
//------------------------------------------------------------------------------
assign s_axis_a_tready = (state == S_COMPUTE) && s_axis_b_tvalid;
assign s_axis_b_tready = (state == S_COMPUTE) && s_axis_a_tvalid;

wire ab_fire;

assign ab_fire = (state == S_COMPUTE) &&
                 s_axis_a_tvalid &&
                 s_axis_b_tvalid &&
                 s_axis_a_tready &&
                 s_axis_b_tready;

//------------------------------------------------------------------------------
// Systolic array inputs
//------------------------------------------------------------------------------
wire [N*16-1:0] sa_a_in;
wire [N*16-1:0] sa_b_in;

assign sa_a_in = ab_fire ? s_axis_a_tdata : {(N*16){1'b0}};
assign sa_b_in = ab_fire ? s_axis_b_tdata : {(N*16){1'b0}};

//------------------------------------------------------------------------------
// Systolic array controls
//------------------------------------------------------------------------------
wire         sa_accumulate;
wire         sa_acc_clear;
wire [N-1:0] sa_drain_row;

// Accumulate during real input beats and during array flush.
// During ARRAY_FLUSH, input is zero, but data already inside the array keeps moving.
assign sa_accumulate = ab_fire || (state == S_ARRAY_FLUSH);

assign sa_acc_clear = (state == S_CLEAR);

// Hold selected row during DRAIN_REQ and DRAIN_CAP.
assign sa_drain_row = ((state == S_DRAIN_REQ) || (state == S_DRAIN_CAP)) ?
                      ({{(N-1){1'b0}}, 1'b1} << drain_cnt) :
                      {N{1'b0}};

//------------------------------------------------------------------------------
// Systolic array output
//------------------------------------------------------------------------------
wire [N*16-1:0] sa_c_row;
wire            sa_c_valid;

//------------------------------------------------------------------------------
// Systolic array instance
//------------------------------------------------------------------------------
systolic_16x16 #(
    .N(N)
) u_array (
    .clk         (aclk),
    .rst_n       (aresetn),

    .accumulate  (sa_accumulate),
    .acc_clear   (sa_acc_clear),
    .drain_row   (sa_drain_row),

    .a_cols_in   (sa_a_in),
    .b_rows_in   (sa_b_in),

    .c_row_out   (sa_c_row),
    .c_row_valid (sa_c_valid)
);

//------------------------------------------------------------------------------
// FSM state register
//------------------------------------------------------------------------------
always @(posedge aclk or negedge aresetn) begin
    if (!aresetn)
        state <= S_IDLE;
    else
        state <= state_nxt;
end

//------------------------------------------------------------------------------
// FSM next-state logic
//------------------------------------------------------------------------------
always @(*) begin
    state_nxt = state;

    case (state)

        S_IDLE: begin
            if (s_axis_a_tvalid && s_axis_b_tvalid)
                state_nxt = S_CLEAR;
        end

        S_CLEAR: begin
            state_nxt = S_COMPUTE;
        end

        S_COMPUTE: begin
            if (ab_fire && s_axis_a_tlast && s_axis_b_tlast)
                state_nxt = S_ARRAY_FLUSH;
        end

        S_ARRAY_FLUSH: begin
            if (flush_cnt == ARRAY_FLUSH_CYCLES - 1)
                state_nxt = S_MUL_FLUSH;
        end

        S_MUL_FLUSH: begin
            if (flush_cnt == MUL_FLUSH_CYCLES - 1)
                state_nxt = S_DRAIN_REQ;
        end

        S_DRAIN_REQ: begin
            state_nxt = S_DRAIN_CAP;
        end

        S_DRAIN_CAP: begin
            if (drain_cnt == N - 1)
                state_nxt = S_OUTPUT;
            else
                state_nxt = S_DRAIN_REQ;
        end

        S_OUTPUT: begin
            if (m_axis_c_tvalid && m_axis_c_tready && (out_cnt == N - 1))
                state_nxt = S_IDLE;
        end

        default: begin
            state_nxt = S_IDLE;
        end

    endcase
end

//------------------------------------------------------------------------------
// Counters and result buffer capture
//------------------------------------------------------------------------------
integer i;

always @(posedge aclk or negedge aresetn) begin
    if (!aresetn) begin
        k_cnt     <= 0;
        flush_cnt <= 0;
        drain_cnt <= 0;
        out_cnt   <= 0;

        for (i = 0; i < N; i = i + 1) begin
            result_buf[i] <= {(N*16){1'b0}};
        end
    end else begin
        case (state)

            S_IDLE: begin
                k_cnt     <= 0;
                flush_cnt <= 0;
                drain_cnt <= 0;
                out_cnt   <= 0;
            end

            S_CLEAR: begin
                k_cnt     <= 0;
                flush_cnt <= 0;
                drain_cnt <= 0;
                out_cnt   <= 0;

                for (i = 0; i < N; i = i + 1) begin
                    result_buf[i] <= {(N*16){1'b0}};
                end
            end

            S_COMPUTE: begin
                flush_cnt <= 0;

                if (ab_fire)
                    k_cnt <= k_cnt + 1'b1;
            end

            S_ARRAY_FLUSH: begin
                if (flush_cnt == ARRAY_FLUSH_CYCLES - 1)
                    flush_cnt <= 0;
                else
                    flush_cnt <= flush_cnt + 1'b1;
            end

            S_MUL_FLUSH: begin
                if (flush_cnt == MUL_FLUSH_CYCLES - 1)
                    flush_cnt <= 0;
                else
                    flush_cnt <= flush_cnt + 1'b1;
            end

            S_DRAIN_REQ: begin
                // drain_row is asserted combinationally.
                // PE captures acc at the clock edge.
            end

            S_DRAIN_CAP: begin
                // Capture drained row.
                result_buf[drain_cnt] <= sa_c_row;

                if (drain_cnt != N - 1)
                    drain_cnt <= drain_cnt + 1'b1;
            end

            S_OUTPUT: begin
                if (m_axis_c_tvalid && m_axis_c_tready) begin
                    if (out_cnt == N - 1)
                        out_cnt <= 0;
                    else
                        out_cnt <= out_cnt + 1'b1;
                end
            end

            default: begin
                k_cnt     <= 0;
                flush_cnt <= 0;
                drain_cnt <= 0;
                out_cnt   <= 0;
            end

        endcase
    end
end

//------------------------------------------------------------------------------
// AXI4-Stream output
//
// Use combinational output so tdata/tvalid/tlast stay aligned with out_cnt.
//------------------------------------------------------------------------------
assign m_axis_c_tvalid = (state == S_OUTPUT);
assign m_axis_c_tdata  = result_buf[out_cnt];
assign m_axis_c_tlast  = (state == S_OUTPUT) && (out_cnt == N - 1);

endmodule