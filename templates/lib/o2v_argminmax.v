// o2v_argminmax — ArgMax/ArgMin pe ultima axă, date întregi (plan v5 M6).
// Verilog-2001.
//
// Pentru fiecare rând „outer" (L elemente contigue), găsește indicele i64 al
// maximului (IS_MAX=1) sau minimului (IS_MAX=0). Egalitate: primul (SEL_LAST=0)
// sau ultimul (SEL_LAST=1). Comparație cu/fără semn prin SGN. Clasa E.
//
// v0.1: date întregi (comparație aritmetică directă). ArgMax pe float necesită
// comparație FP (iterație ulterioară). Ieșirea e i64 (64 de biți).

module o2v_argminmax #(
    parameter W        = 32,
    parameter SGN      = 1,
    parameter IS_MAX   = 1,
    parameter SEL_LAST = 0,
    parameter L        = 1,     // lungimea axei reduse
    parameter OUTER    = 1,     // numărul de rânduri
    parameter AW_IN0   = 1,
    parameter AW_OUT   = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W-1:0]       in0_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [63:0]        out_wdata,
    output wire               out_we
);
    localparam S_IDLE = 3'd0, S_ADDR = 3'd1, S_CMP = 3'd2, S_WR = 3'd3, S_DONE = 3'd4;
    reg [2:0] state;
    reg [31:0] o;      // rândul curent
    reg [31:0] j;      // poziția curentă pe axă
    reg [W-1:0] best_val;
    reg [31:0]  best_idx;

    wire [31:0] addr = o * L + j;
    assign in0_addr = addr[AW_IN0-1:0];
    assign out_addr = o[AW_OUT-1:0];
    assign out_wdata = {32'd0, best_idx};
    assign out_we = (state == S_WR);

    // Comparație: e in0_rdata „mai bun" decât best_val?
    wire signed [W-1:0] cur_s  = in0_rdata;
    wire signed [W-1:0] best_s = best_val;
    wire gt = SGN ? (cur_s > best_s) : (in0_rdata > best_val);
    wire lt = SGN ? (cur_s < best_s) : (in0_rdata < best_val);
    wire eq = (in0_rdata == best_val);
    // „strict mai bun" după direcție:
    wire strictly_better = IS_MAX ? gt : lt;
    // la egalitate, înlocuim doar dacă SEL_LAST:
    wire better = strictly_better || (SEL_LAST && eq);

    wire last_j   = (j == L - 1);
    wire last_row = (o == OUTER - 1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            o <= 0; j <= 0; best_val <= 0; best_idx <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin o <= 0; j <= 0; state <= S_ADDR; end
                S_ADDR: state <= S_CMP;            // in0_rdata valid în S_CMP
                S_CMP: begin
                    if (j == 0) begin
                        best_val <= in0_rdata; best_idx <= 0;
                    end else if (better) begin
                        best_val <= in0_rdata; best_idx <= j;
                    end
                    if (last_j) state <= S_WR;
                    else begin j <= j + 1; state <= S_ADDR; end
                end
                S_WR: begin
                    if (last_row) state <= S_DONE;
                    else begin o <= o + 1; j <= 0; state <= S_ADDR; end
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
