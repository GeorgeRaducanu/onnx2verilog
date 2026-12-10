// Verifică o2v_fp_widen: float(EXP,MAN) -> f32 exact. Parametric -DEXP -DMAN.
`timescale 1ns/1ps
`ifndef EXP
`define EXP 5
`endif
`ifndef MAN
`define MAN 10
`endif
module tb_widen;
    localparam FW = `EXP + `MAN + 1;
    reg  [FW-1:0] x;
    wire [31:0]   y;
    o2v_fp_widen #(.EXP(`EXP), .MAN(`MAN)) dut (.x(x), .y(y));

    integer fd, r, errors, total, first_bad;
    reg [31:0] xin, exp;
    initial begin
        errors = 0; total = 0; first_bad = -1;
        fd = $fopen(`VECFILE, "r");
        if (fd == 0) begin $display("nu pot deschide %s", `VECFILE); $finish; end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h\n", xin, exp);
            if (r == 2) begin
                x = xin[FW-1:0];
                #1;
                total = total + 1;
                if (y !== exp) begin
                    errors = errors + 1;
                    if (first_bad == -1) begin
                        first_bad = total;
                        $display("MISMATCH #%0d x=%h got=%08h exp=%08h",
                                 total, xin, y, exp);
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("WIDEN PASS %0d/%0d", total, total);
        else $display("WIDEN FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
