// Verifică o2v_fp_narrow: f32 -> float(EXP,MAN) RNE. Parametric -DEXP -DMAN.
`timescale 1ns/1ps
`ifndef EXP
`define EXP 5
`endif
`ifndef MAN
`define MAN 10
`endif
module tb_narrow;
    localparam FW = `EXP + `MAN + 1;
    reg  [31:0]   x;
    wire [FW-1:0] y;
    o2v_fp_narrow #(.EXP(`EXP), .MAN(`MAN)) dut (.x(x), .y(y));

    integer fd, r, errors, total, first_bad;
    reg [31:0] xin, exp;
    initial begin
        errors = 0; total = 0; first_bad = -1;
        fd = $fopen(`VECFILE, "r");
        if (fd == 0) begin $display("nu pot deschide %s", `VECFILE); $finish; end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h\n", xin, exp);
            if (r == 2) begin
                x = xin;
                #1;
                total = total + 1;
                if (y !== exp[FW-1:0]) begin
                    errors = errors + 1;
                    if (first_bad == -1) begin
                        first_bad = total;
                        $display("MISMATCH #%0d x=%08h got=%h exp=%h",
                                 total, xin, y, exp[FW-1:0]);
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("NARROW PASS %0d/%0d", total, total);
        else $display("NARROW FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
