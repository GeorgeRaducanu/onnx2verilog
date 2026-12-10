// Verifică o2v_fp_div (combinațional) față de numpy np.float32 a/b.
// Citește v_div.txt: linii "a b expected" (hex 8 cifre). NaN de ieșire
// canonicalizat la 0x7FC00000 de generator; nucleul emite NaN canonic.
`timescale 1ns/1ps
`ifndef EXP
`define EXP 8
`endif
`ifndef MAN
`define MAN 23
`endif
`ifndef VECFILE
`define VECFILE "v_div.txt"
`endif
module tb_fp_div;
    localparam W = `EXP + `MAN + 1;
    reg  [W-1:0] a, b;
    wire [W-1:0] y;

    o2v_fp_div #(.EXP(`EXP), .MAN(`MAN)) dut (.a(a), .b(b), .y(y));

    integer fd, r, errors, total, first_bad;
    reg [63:0] av, bv, ev;
    initial begin
        errors = 0; total = 0; first_bad = -1;
        fd = $fopen(`VECFILE, "r");
        if (fd == 0) begin $display("nu pot deschide %s", `VECFILE); $finish; end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h %h\n", av, bv, ev);
            if (r == 3) begin
                a = av[W-1:0]; b = bv[W-1:0];
                #1;
                total = total + 1;
                if (y !== ev[W-1:0]) begin
                    errors = errors + 1;
                    if (first_bad == -1) begin
                        first_bad = total;
                        $display("MISMATCH #%0d a=%h b=%h got=%h exp=%h",
                                 total, av[W-1:0], bv[W-1:0], y, ev[W-1:0]);
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("DIV PASS %0d/%0d", total, total);
        else $display("DIV FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
