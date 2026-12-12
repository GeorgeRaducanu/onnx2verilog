// o2v_cmp — comparație elementwise binară -> bool (8 biți), cu broadcast rank-4.
// Generator onnx2verilog v0.1. Verilog-2001.
//
// Compară două intrări de lățime WI și scrie un bool pe 8 biți (0/1).
//   OP: 0=Equal, 1=Greater, 2=Less, 3=GreaterOrEqual, 4=LessOrEqual
//   SGN:      1 = întregi cu semn, 0 = întregi fără semn (ignorat dacă IS_FLOAT)
//   IS_FLOAT: 1 = compară pe VALOARE float (EXP/MAN), cu semantica IEEE/ONNX:
//             orice operand NaN => Equal/Greater/Less/GE/LE toate false; -0==+0.
// Comparația float pe biți respectă ordinea numerică (ca în o2v_fp_binary):
// semne diferite => negativul e mai mic (±0 egale); ambele pozitive => ordinea
// pe biți = ordinea numerică; ambele negative => ordinea pe biți inversă.
//
// Broadcast prin strides pe 4 axe (0 pe axa de broadcast). Interfața standard §6.
// Ieșirea (bool) are mereu 8 biți; intrările au WI biți.

module o2v_cmp #(
    parameter WI      = 32,    // lățimea intrărilor
    parameter SGN     = 1,
    parameter OP      = 0,
    parameter IS_FLOAT = 0,
    parameter EXP     = 8,     // folosit doar dacă IS_FLOAT
    parameter MAN     = 23,
    parameter NUMEL   = 1,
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
    input  wire [WI-1:0]      in0_rdata,
    output wire [AW_IN1-1:0]  in1_addr,
    input  wire [WI-1:0]      in1_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [7:0]         out_wdata,
    output wire               out_we
);
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;

    reg [31:0] c0, c1, c2, c3, k;

    wire [31:0] addr_a = c0*A0 + c1*A1 + c2*A2 + c3*A3;
    wire [31:0] addr_b = c0*B0 + c1*B1 + c2*B2 + c3*B3;
    assign in0_addr = addr_a[AW_IN0-1:0];
    assign in1_addr = addr_b[AW_IN1-1:0];
    assign out_addr = k[AW_OUT-1:0];

    // --- Comparație întreagă (cu/fără semn). ---
    wire signed [WI-1:0] a_s = in0_rdata;
    wire signed [WI-1:0] b_s = in1_rdata;
    wire int_eq = (in0_rdata == in1_rdata);
    wire int_lt = SGN ? (a_s < b_s) : (in0_rdata < in1_rdata);
    wire int_gt = SGN ? (a_s > b_s) : (in0_rdata > in1_rdata);

    // --- Comparație float pe valoare (EXP/MAN), cu NaN. ---
    localparam EMAX = (1 << EXP) - 1;
    wire        sa = in0_rdata[WI-1];
    wire        sb = in1_rdata[WI-1];
    wire [EXP-1:0] ea = in0_rdata[WI-2:MAN];
    wire [EXP-1:0] eb = in1_rdata[WI-2:MAN];
    wire [MAN-1:0] fa = in0_rdata[MAN-1:0];
    wire [MAN-1:0] fb = in1_rdata[MAN-1:0];
    wire a_nan = (ea == EMAX) && (fa != 0);
    wire b_nan = (eb == EMAX) && (fb != 0);
    wire any_nan = a_nan || b_nan;
    wire a_is_zero = (ea == 0) && (fa == 0);
    wire b_is_zero = (eb == 0) && (fb == 0);
    wire [WI-2:0] mag_a = in0_rdata[WI-2:0];
    wire [WI-2:0] mag_b = in1_rdata[WI-2:0];

    reg flt_lt, flt_eq;
    always @(*) begin
        if (a_is_zero && b_is_zero) begin
            // ±0 egale ca valoare.
            flt_eq = 1'b1;
            flt_lt = 1'b0;
        end else if (sa != sb) begin
            flt_eq = 1'b0;
            flt_lt = sa; // a negativ => a mai mic
        end else if (!sa) begin
            flt_eq = (mag_a == mag_b);
            flt_lt = (mag_a < mag_b); // ambele pozitive
        end else begin
            flt_eq = (mag_a == mag_b);
            flt_lt = (mag_a > mag_b); // ambele negative
        end
    end
    wire flt_gt = !flt_eq && !flt_lt;

    // Rezultatul selectat (1 bit), apoi zero-extins la bool pe 8 biți.
    wire is_eq = IS_FLOAT ? (!any_nan && flt_eq) : int_eq;
    wire is_lt = IS_FLOAT ? (!any_nan && flt_lt) : int_lt;
    wire is_gt = IS_FLOAT ? (!any_nan && flt_gt) : int_gt;

    reg res;
    always @(*) begin
        case (OP)
            0: res = is_eq;             // Equal
            1: res = is_gt;             // Greater
            2: res = is_lt;             // Less
            3: res = is_gt || is_eq;    // GreaterOrEqual
            4: res = is_lt || is_eq;    // LessOrEqual
            default: res = 1'b0;
        endcase
    end

    assign out_wdata = {7'b0, res};
    assign out_we = (state == S_WR);

    wire last = (k == NUMEL-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0;
            c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0; k <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0; k <= 0;
                    state <= S_ADDR;
                end
                S_ADDR: state <= S_WR;
                S_WR: begin
                    if (last) state <= S_DONE;
                    else begin
                        k <= k + 1;
                        if (c3 == D3-1) begin
                            c3 <= 0;
                            if (c2 == D2-1) begin
                                c2 <= 0;
                                if (c1 == D1-1) begin c1 <= 0; c0 <= c0 + 1; end
                                else c1 <= c1 + 1;
                            end else c2 <= c2 + 1;
                        end else c3 <= c3 + 1;
                        state <= S_ADDR;
                    end
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
