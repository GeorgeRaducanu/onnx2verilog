// o2v_fp_binary — schelet elementwise binar în virgulă mobilă, cu broadcast.
// Generator onnx2verilog v0.1. Verilog-2001.
//
// Parametrizat EXP/MAN (f32 = 8/23) și operație OP:
//   OP: 0=Add, 1=Sub, 2=Mul, 3=Max, 4=Min, 5=Div
// Add/Sub/Mul/Div folosesc nucleele IEEE-754 o2v_fp_add / o2v_fp_mul / o2v_fp_div
// (RNE, subnormale, ±inf, NaN canonic). Sub = Add cu semnul lui b inversat.
// Max/Min reproduc exact
// semantica maxNum/minNum a `ref`-ului (Rust f32::max/min, independentă de ordine):
// orice NaN => NaN canonic; Max(-0,+0) => +0, Min(-0,+0) => -0.
//
// Broadcast prin strides pe 4 axe (0 pe axa de broadcast). Interfața standard §6.

module o2v_fp_binary #(
    parameter EXP   = 8,
    parameter MAN   = 23,
    parameter OP    = 0,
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

    // Doar nucleul selectat de OP este elaborat; celelalte nu ajung în netlist.
    wire [W-1:0] op_y;
    generate
        if (OP == 0 || OP == 1) begin : g_add
            // Add / Sub: Sub inversează semnul lui b.
            wire [W-1:0] b_neg = {~in1_rdata[W-1], in1_rdata[W-2:0]};
            wire [W-1:0] add_b = (OP == 1) ? b_neg : in1_rdata;
            o2v_fp_add #(.EXP(EXP), .MAN(MAN)) u_add
                (.a(in0_rdata), .b(add_b), .y(op_y));
        end else if (OP == 2) begin : g_mul
            o2v_fp_mul #(.EXP(EXP), .MAN(MAN)) u_mul
                (.a(in0_rdata), .b(in1_rdata), .y(op_y));
        end else if (OP == 3 || OP == 4) begin : g_cmp
            // Decodare pentru Max/Min.
            localparam EMAX = (1 << EXP) - 1;
            wire        sa = in0_rdata[W-1];
            wire        sb = in1_rdata[W-1];
            wire [EXP-1:0] ea = in0_rdata[W-2:MAN];
            wire [EXP-1:0] eb = in1_rdata[W-2:MAN];
            wire [MAN-1:0] fa = in0_rdata[MAN-1:0];
            wire [MAN-1:0] fb = in1_rdata[MAN-1:0];
            wire a_nan = (ea == EMAX) && (fa != 0);
            wire b_nan = (eb == EMAX) && (fb != 0);

            wire a_is_zero = (ea == 0) && (fa == 0);
            wire b_is_zero = (eb == 0) && (fb == 0);

            // Comparație a < b pe float (fără NaN). Pentru magnitudine folosim biții
            // (valabil IEEE): dacă semne diferite, negativul e mai mic (dar ±0 egale);
            // dacă ambele pozitive, ordinea pe biți coincide cu ordinea numerică;
            // dacă ambele negative, ordinea pe biți e inversă.
            wire [W-2:0] mag_a = in0_rdata[W-2:0];
            wire [W-2:0] mag_b = in1_rdata[W-2:0];
            reg a_lt_b;
            always @(*) begin
                if (a_is_zero && b_is_zero) begin
                    // ±0: maxNum(-0,+0)=+0, minNum(-0,+0)=-0 (ca Rust f32::max/min).
                    // Tratăm -0 ca fiind „mai mic" decât +0, independent de ordine.
                    a_lt_b = (sa && !sb);
                end else if (sa != sb) begin
                    a_lt_b = sa; // a negativ => a mai mic
                end else if (!sa) begin
                    a_lt_b = (mag_a < mag_b); // ambele pozitive
                end else begin
                    a_lt_b = (mag_a > mag_b); // ambele negative
                end
            end

            wire [W-1:0] nan_canon = {1'b0, {EXP{1'b1}}, 1'b1, {(MAN-1){1'b0}}};
            reg [W-1:0] cmp_y;
            always @(*) begin
                if (a_nan || b_nan) cmp_y = nan_canon;
                else if (OP == 3) cmp_y = a_lt_b ? in1_rdata : in0_rdata; // Max
                else              cmp_y = a_lt_b ? in0_rdata : in1_rdata; // Min
            end
            assign op_y = cmp_y;
        end else if (OP == 5) begin : g_div
            o2v_fp_div #(.EXP(EXP), .MAN(MAN)) u_div
                (.a(in0_rdata), .b(in1_rdata), .y(op_y));
        end else begin : g_default
            assign op_y = {W{1'b0}};
        end
    endgenerate
    assign out_wdata = op_y;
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
