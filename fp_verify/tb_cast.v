// Verifică datapath-ul combinațional din o2v_cast_fp_int față de numpy/Rust.
// Citește cast_<dir>.txt: linii "in expected" (hex). Pentru DIR=0 (float->int)
// citește dut.int_out; pentru DIR=1 (int->float) citește dut.f_out.
// Parametric în EXP/MAN prin -DEXP= -DMAN= (implicit f32).
`timescale 1ns/1ps
`ifndef EXP
`define EXP 8
`endif
`ifndef MAN
`define MAN 23
`endif
module tb_cast;
    localparam FW = `EXP + `MAN + 1;
    reg  [63:0] inw;
    wire [63:0] ir = inw;

    // Instanțiem pe lățimea maximă (64) pentru a acoperi i64.
    o2v_cast_fp_int #(.EXP(`EXP), .MAN(`MAN), .DIR(`DIR), .INT_W(`INTW),
        .INT_SGN(`SGN), .W_IN(`WIN), .W_OUT(`WOUT), .NUMEL(1)) dut (
        .clk(1'b0), .rst_n(1'b1), .start(1'b0),
        .done(), .in0_addr(), .in0_rdata(ir[`WIN-1:0]),
        .out_addr(), .out_wdata(), .out_we());

    integer fd, r, errors, total, first_bad;
    reg [63:0] in_v, exp_v, got_v;
    initial begin
        errors = 0; total = 0; first_bad = -1;
        fd = $fopen(`VECFILE, "r");
        if (fd == 0) begin $display("nu pot deschide %s", `VECFILE); $finish; end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h\n", in_v, exp_v);
            if (r == 2) begin
                inw = in_v;
                #1;
                if (`DIR == 0) got_v = {{(64-`WOUT){1'b0}}, dut.int_out};
                else           got_v = {{(64-FW){1'b0}}, dut.f_out};
                total = total + 1;
                if (got_v[`WOUT-1:0] !== exp_v[`WOUT-1:0]) begin
                    errors = errors + 1;
                    if (first_bad == -1) begin
                        first_bad = total;
                        $display("MISMATCH #%0d in=%h got=%h exp=%h",
                                 total, in_v, got_v, exp_v);
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("CAST PASS %0d/%0d", total, total);
        else $display("CAST FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
