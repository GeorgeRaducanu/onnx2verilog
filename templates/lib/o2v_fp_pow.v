// o2v_fp_pow — Pow(a,b) = exp(b·log a) f32, cu broadcast rank-4 (M7). Verilog-2001.
// Bit-exact cu refs::transcendental::pow_f32. Cazuri: b==0 -> 1; a==0 -> 0;
// a<0 -> NaN; NaN -> NaN. Reutilizează o2v_log + o2v_exp.

module o2v_fp_pow #(
    parameter EXP   = 8,
    parameter MAN   = 23,
    parameter NUMEL = 1,
    parameter D0 = 1, parameter D1 = 1, parameter D2 = 1, parameter D3 = 1,
    parameter A0 = 0, parameter A1 = 0, parameter A2 = 0, parameter A3 = 1,
    parameter B0 = 0, parameter B1 = 0, parameter B2 = 0, parameter B3 = 1,
    parameter AW_IN0 = 1,
    parameter AW_IN1 = 1,
    parameter AW_OUT = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [EXP+MAN:0]   in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [EXP+MAN:0]   in1_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [EXP+MAN:0]   out_wdata,
    output wire               out_we
);
    localparam W = EXP + MAN + 1;
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] c0, c1, c2, c3, k;

    wire [31:0] addr_a = c0*A0 + c1*A1 + c2*A2 + c3*A3;
    wire [31:0] addr_b = c0*B0 + c1*B1 + c2*B2 + c3*B3;
    assign in0_addr = addr_a[AW_IN0-1:0];
    assign in1_addr = addr_b[AW_IN1-1:0];
    assign out_addr = k[AW_OUT-1:0];

    wire [31:0] a = in0_rdata;
    wire [31:0] b = in1_rdata;

    // log(a), then b·log(a), then exp.
    wire [31:0] la, bla, ey;
    o2v_log #(.EXP(8),.MAN(23)) u_log (.x(a), .y(la));
    o2v_fp_mul #(.EXP(8),.MAN(23)) u_bla (.a(b), .b(la), .y(bla));
    o2v_exp #(.EXP(8),.MAN(23)) u_exp (.x(bla), .y(ey));

    // Cazuri speciale (ordine ca ref): NaN a/b -> NaN; b==0 -> 1; a==0 -> 0; a<0 -> NaN.
    localparam [31:0] ONE = 32'h3F800000;
    wire [7:0] ae = a[30:23], be = b[30:23];
    wire [22:0] af = a[22:0], bf = b[22:0];
    wire a_nan = (ae==8'hFF)&&(af!=0);
    wire b_nan = (be==8'hFF)&&(bf!=0);
    wire a_zero = (ae==0)&&(af==0);
    wire b_zero = (be==0)&&(bf==0);
    wire a_neg = a[31] && !a_zero;
    wire [31:0] pow_y = (a_nan||b_nan) ? 32'h7FC00000 :
                        b_zero          ? ONE :
                        a_zero          ? 32'h00000000 :
                        a_neg           ? 32'h7FC00000 :
                        ey;

    assign out_wdata = pow_y;
    assign out_we = (state == S_WR);
    wire last = (k == NUMEL-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            c0<=0; c1<=0; c2<=0; c3<=0; k<=0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin c0<=0;c1<=0;c2<=0;c3<=0;k<=0; state<=S_ADDR; end
                S_ADDR: state <= S_WR;
                S_WR: begin
                    if (last) state <= S_DONE;
                    else begin
                        k <= k + 1;
                        if (c3==D3-1) begin c3<=0;
                            if (c2==D2-1) begin c2<=0;
                                if (c1==D1-1) begin c1<=0; c0<=c0+1; end else c1<=c1+1;
                            end else c2<=c2+1;
                        end else c3<=c3+1;
                        state <= S_ADDR;
                    end
                end
                S_DONE: begin done<=1'b1; state<=S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
