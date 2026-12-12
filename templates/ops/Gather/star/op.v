// o2v_gather — Gather(data, indices, axis=0) cu indici din date (plan v5 M6).
// Verilog-2001.
//
// Embedding: out[g, d] = data[indices[g], d], pentru g in [0,N_IDX), d in
// [0,INNER). Indicii vin dintr-un tensor de intrare (runtime), nu dintr-un ROM.
// Clasa E. Pipeline per element de ieșire (ROM/RAM sincrone, 1 ciclu latență):
//   S_IDX  : prezintă in1_addr = g           -> idx valid în S_SRC
//   S_SRC  : latch idx; prezintă in0_addr = idx*INNER + d -> data valid în S_WR
//   S_WR   : scrie out[k]
// (Gather NU face aritmetică pe valori — doar pe adrese; clasa E.)

module o2v_gather #(
    parameter W      = 32,     // lățimea datelor
    parameter IW     = 64,     // lățimea indicilor (i32/i64)
    parameter INNER  = 1,      // elemente per rând (produsul dim după axa 0)
    parameter NUMEL  = 1,      // elemente de ieșire = N_IDX*INNER
    parameter AW_IN0 = 1,      // adresă date
    parameter AW_IN1 = 1,      // adresă indici
    parameter AW_OUT = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W-1:0]       in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [IW-1:0]      in1_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W-1:0]       out_wdata,
    output wire               out_we
);
    localparam S_IDLE = 3'd0, S_IDX = 3'd1, S_SRC = 3'd2, S_WR = 3'd3, S_DONE = 3'd4;
    reg [2:0] state;
    reg [31:0] k;             // index plat de ieșire

    wire [31:0] g = k / INNER;   // care index (rând)
    wire [31:0] d = k % INNER;   // offset în rând

    // Indicele latch-uit (semnat; negativ e invalid în v0.1, dar păstrăm semnul).
    reg signed [IW-1:0] idx;
    // Adresa sursă din indicele proaspăt (S_SRC) sau latch-uit.
    wire signed [IW-1:0] idx_now = (state == S_SRC) ? $signed(in1_rdata) : idx;
    wire [31:0] src = idx_now[31:0] * INNER + d;

    assign in1_addr = g[AW_IN1-1:0];
    assign in0_addr = src[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];
    assign out_wdata = in0_rdata;
    assign out_we = (state == S_WR);

    wire last = (k == NUMEL - 1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0; k <= 0; idx <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin k <= 0; state <= S_IDX; end
                S_IDX:  state <= S_SRC;                 // in1_rdata valid în S_SRC
                S_SRC:  begin idx <= $signed(in1_rdata); state <= S_WR; end
                S_WR:   begin
                    if (last) state <= S_DONE;
                    else begin k <= k + 1; state <= S_IDX; end
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
