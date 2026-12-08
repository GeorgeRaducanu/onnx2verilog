// o2v_relu_i32 — Relu elementwise pe i32 (plan §5, §6). Clasa E.
// Generator onnx2verilog v0.1. Verilog-2001.
//
// Relu(x) = max(x, 0). Semnul pe i32: bit 31. Dacă negativ -> 0, altfel x.
//
// Pipeline pe element k:
//   S_ADDR: prezintă adresa in0 pentru k.
//   S_WR  : rdata valid -> out_we=1; la posedge scrie out[k], avansează la k+1.

module o2v_relu_i32 #(
    parameter NUMEL = 1,
    parameter AW_IN0 = 1,
    parameter AW_OUT = 1
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 start,
    output reg                  done,
    output wire [AW_IN0-1:0]    in0_addr,
    input  wire [31:0]          in0_rdata,
    output wire [AW_OUT-1:0]    out_addr,
    output wire [31:0]          out_wdata,
    output wire                 out_we
);
    localparam S_IDLE = 2'd0, S_ADDR = 2'd1, S_WR = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [31:0] k;

    assign in0_addr  = k[AW_IN0-1:0];
    assign out_addr  = k[AW_OUT-1:0];
    // i32 negativ (bit de semn) -> 0, altfel valoarea.
    assign out_wdata = in0_rdata[31] ? 32'd0 : in0_rdata;
    assign out_we    = (state == S_WR);

    wire last = (k == NUMEL-1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done  <= 1'b0;
            k     <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        k <= 0;
                        state <= S_ADDR;
                    end
                end
                S_ADDR: state <= S_WR;
                S_WR: begin
                    if (last) begin
                        state <= S_DONE;
                    end else begin
                        k <= k + 1;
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
