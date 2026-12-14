; =============================================================================
; BandTest_Vertical_B1.lsp
; ISOLATED BAND TEST (4 vertical pillars) - BAND 1 of 4  (layers 0-49)
; =============================================================================
;
; 4-BAND SEQUENTIAL PRINT. Run A->B->C->D in order.
; Between bands: (1) set VMTools scan speed, (2) RAISE NOZZLE Z.
;
; *** SET BEFORE THIS BAND ***
;   >>> SCAN SPEED: 0.15 mm/s <<<
;   >>> RAISE NOZZLE Z: +0 um from band-A start <<<
;       (holds standoff constant as pillar grows 100um/band @2um/layer;
;        also lifts nozzle clear of pillar top -> prevents toppling)
;
; *** ABSOLUTE ORIGIN PRESERVED (XY) ***
;   All bands share 0,0. arc_cx = cell_ox + k_global*dx (constant dx per
;   column -> straight lean, no kink). Never recenter on last arc.
;
; GEOMETRY:
;   Layer height 2.0um (pillar styles, less atomization). 200 layers = 400um tall.
;   Droplet 30um base (ArcR 15um, validated vs colleague R15 + literature).
;   Gentle diameter taper 30/27/24/21um for residual defocus.
;   Angle = atan(2.0um / dx).
;
; THIS BAND: diameter 30um (ArcR 15.0um = 0.0150mm)
;
; ISOLATED TEST: 4 vertical pillars (1 col x 4 rows), 500um spacing.
; Vertical (dx=0) - validates taper + speed + Z-lift alone.
; Full stack 4 bands = 200 layers = 400um tall.
; 
; HOW TO RUN: Load via APPLOAD, type BandTest_Vertical_B1, press Enter.
; UNITS: Millimeters.
; =============================================================================

(defun c:BandTest_Vertical_B1 ( / )

  (setq
    ArcR   0.0150
    ArcA   (* 350 (/ pi 180))
    k_start 0
    k_end   50
    Nrows  4
    cell_gap 0.5
  )
  (setq label_layer "LABEL_GRID")

  (setq all_cells (list))
  (setq row 0)
  (repeat Nrows
    (setq cell_oy (* row cell_gap))
    (setq arc_layer (strcat "BANDTEST_B1_R" (itoa row)))
    (bt-make-layer arc_layer 1)
    (setq all_cells (append all_cells
      (list (list row 0.0 cell_oy arc_layer))))
    (setq row (1+ row))
  )
  (bt-make-layer label_layer 3)

  (setq k k_start)
  (repeat (- k_end k_start)
    (setq Arc_StartA (* k (/ pi 2)))
    (setq Arc_EndA   (+ Arc_StartA ArcA))
    (setq ri 0)
    (repeat Nrows
      (setq cdata nil)
      (foreach cell all_cells (if (= (nth 0 cell) ri) (setq cdata cell)))
      (if cdata
        (progn
          (setq cell_ox (nth 1 cdata))
          (setq cell_oy (nth 2 cdata))
          (setq arc_layer (nth 3 cdata))
          (setq arc_cx cell_ox)
          (setq arc_cy cell_oy)
          (command "._-layer" "_s" arc_layer "")
          (entmake (list (cons 0 "Arc") (cons 10 (list arc_cx arc_cy 0))
                         (cons 40 ArcR) (cons 50 Arc_StartA) (cons 51 Arc_EndA)))
        )
      )
      (setq ri (1+ ri))
    )
    (setq k (1+ k))
  )

  (command "._-layer" "_s" label_layer "")
  (setq txt_height 0.060)
  (entmake (list (cons 0 "Text") (cons 10 (list -0.100 -0.300 0))
                 (cons 40 txt_height) (cons 1 "BAND TEST VERTICAL - BAND 1/4  layers 0-49")))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.100 -0.400 0))
                 (cons 40 txt_height) (cons 1 "SET: speed 0.15mm/s | RAISE Z +0um | dia 30um")))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.100 -0.500 0))
                 (cons 40 txt_height) (cons 1 "4 vertical pillars | 500um spacing | XY origin preserved")))

  (command "._-layer" "_s" "0" "")
  (princ "\nBandTest_Vertical_B1 complete. Band 1/4, 30um dia.")
  (princ "\n  >>> SCAN SPEED: 0.15 mm/s   RAISE NOZZLE Z: +0um <<<")
  (princ "\n  Features: 4 pillars x 50 layers = 200")
  (princ)
)

(defun bt-make-layer (lname lcolor / )
  (command "._-layer" "_n" lname "_c" (itoa lcolor) lname "")
)
; End of BandTest_Vertical_B1.lsp