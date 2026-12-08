// o2v_add_i32 — Add elementwise pe i32, cu broadcast prin strides (plan §6).
// Generator onnx2verilog v0.1. Verilog-2001.
//
// Interfața operatorului (TEMPLATE_CONTRACT.md):
//   start: puls 1 ciclu; done: puls 1 ciclu după ultima scriere.
//   in0/in1: adresă emisă, rdata valid ciclul URMĂTOR (RAM sincronă).
//   out: out_addr/out_wdata/out_we. Scrierea RAM e sincronă (we la posedge).
//
// Pipeline pe element k (contoarele rămân la k pe durata S_ADDR și S_WR):
//   S_ADDR: prezintă adresele in0/in1 pentru k.
//   S_WR  : rdata valid -> out_we=1 (combinatoric); la posedge se scrie out[k]
//           și contoarele avansează la k+1.
//
// Broadcast prin strides (0 pe axa de broadcast). Aritmetică: wrap pe 32b (clasa E).

module o2v_add_i32 #(
    parameter NUMEL = 1,
    parameter D0 = 1,
    parameter D1 = 1,
    parameter D2 = 1,
    parameter D3 = 1,
    parameter A0 = 0, parameter A1 = 0, parameter A2 = 0, parameter A3 = 1,
    parameter B0 = 0, parameter B1 = 0, parameter B2 = 0, parameter B3 = 1,
    parameter AW_IN0 = 1,
    parameter AW_IN1 = 1,
    parameter AW_OUT = 1
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 start,
    output reg                  done,
    output wire [AW_IN0-1:0]    in0_addr,
    input  wire [31:0]          in0_rdata,
    output wire [AW_IN1-1:0]    in1_addr,
    input  wire [31:0]          in1_rdata,
    output wire [AW_OUT-1:0]    out_addr,
    output wire [31:0]          out_wdata,
    output wire                 out_we
);
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;

    reg [31:0] c0, c1, c2, c3;  // contoare pe 4 axe pentru elementul k
    reg [31:0] k;

    wire [31:0] addr_a = c0*A0 + c1*A1 + c2*A2 + c3*A3;
    wire [31:0] addr_b = c0*B0 + c1*B1 + c2*B2 + c3*B3;
    assign in0_addr = addr_a[AW_IN0-1:0];
    assign in1_addr = addr_b[AW_IN1-1:0];

    assign out_addr  = k[AW_OUT-1:0];
    assign out_wdata = in0_rdata + in1_rdata;
    assign out_we    = (state == S_WR);

    wire last = (k == NUMEL-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done  <= 1'b0;
            c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0;
            k  <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        c0 <= 0; c1 <= 0; c2 <= 0; c3 <= 0;
                        k  <= 0;
                        state <= S_ADDR;
                    end
                end
                S_ADDR: state <= S_WR;
                S_WR: begin
                    if (last) begin
                        state <= S_DONE;
                    end else begin
                        k <= k + 1;
                        if (c3 == D3-1) begin
                            c3 <= 0;
                            if (c2 == D2-1) begin
                                c2 <= 0;
                                if (c1 == D1-1) begin
                                    c1 <= 0;
                                    c0 <= c0 + 1;
                                end else c1 <= c1 + 1;
                            end else c2 <= c2 + 1;
                        end else c3 <= c3 + 1;
                        state <= S_ADDR;
                    end
                end
                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
