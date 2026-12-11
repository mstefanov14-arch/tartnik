; =============================================================================
; CriticalAngle_Sweep_B2.lsp
; CRITICAL ANGLE SWEEP 90-50deg - BAND 2 of 4  (layers 50-99)
; =============================================================================
;
; 4-BAND SEQUENTIAL PRINT. Run A->B->C->D in order.
; Between bands: (1) set VMTools scan speed, (2) RAISE NOZZLE Z.
;
; *** SET BEFORE THIS BAND ***
;   >>> SCAN SPEED: 0.2 mm/s <<<
;   >>> RAISE NOZZLE Z: +100 um from band-A start <<<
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
; THIS BAND: diameter 27um (ArcR 13.5um = 0.0135mm)
;
; COLUMNS (constant dx, straight pillars):
;   col0: 90deg  dx=0.0um  (full-pillar drift 0um)
;   col1: 80deg  dx=0.3527um  (full-pillar drift 71um)
;   col2: 70deg  dx=0.7279um  (full-pillar drift 146um)
;   col3: 60deg  dx=1.1547um  (full-pillar drift 231um)
;   col4: 50deg  dx=1.6782um  (full-pillar drift 336um)
; 5 cols x 4 rows = 20 pillars | 500um spacing | overlap 94-100%
; 
; HOW TO RUN: Load via APPLOAD, type CriticalAngle_Sweep_B2, press Enter.
; UNITS: Millimeters.
; =============================================================================

(defun c:CriticalAngle_Sweep_B2 ( / )

  (setq
    ArcR   0.0135
    ArcA   (* 350 (/ pi 180))
    k_start 50
    k_end   100
    Nrows  4
    cell_gap 0.5
  )
  ; dx per layer (mm), constant per column: angles [90, 80, 70, 60, 50]
  (setq dx_list (list 0.0000000 0.0003527 0.0007279 0.0011547 0.0016782))
  (setq label_layer "LABEL_GRID")
  (setq n_cols (length dx_list))
  (setq n_rows Nrows)

  (setq all_cells (list))
  (setq col 0)
  (foreach dx dx_list
    (setq Lx dx)
    (setq row 0)
    (repeat Nrows
      (setq cell_ox (* col cell_gap))
      (setq cell_oy (* row cell_gap))
      (setq arc_layer (strcat "PILLAR_C" (itoa col) "_R" (itoa row)))
      (pg-make-layer arc_layer 1)
      (setq all_cells (append all_cells
        (list (list col row Lx cell_ox cell_oy arc_layer))))
      (setq row (1+ row))
    )
    (setq col (1+ col))
  )
  (pg-make-layer label_layer 3)

  (setq k k_start)
  (repeat (- k_end k_start)
    (setq Arc_StartA (* k (/ pi 2)))
    (setq Arc_EndA   (+ Arc_StartA ArcA))
    (setq ri 0)
    (repeat n_rows
      (setq col_order (list))
      (if (= (rem ri 2) 0)
        (progn (setq ci 0) (repeat n_cols
          (setq col_order (append col_order (list ci))) (setq ci (1+ ci))))
        (progn (setq ci (1- n_cols)) (repeat n_cols
          (setq col_order (append col_order (list ci))) (setq ci (1- ci))))
      )
      (foreach ci col_order
        (setq cdata nil)
        (foreach cell all_cells
          (if (and (= (nth 0 cell) ci) (= (nth 1 cell) ri))
            (setq cdata cell)))
        (if cdata
          (progn
            (setq Lx        (nth 2 cdata))
            (setq cell_ox   (nth 3 cdata))
            (setq cell_oy   (nth 4 cdata))
            (setq arc_layer (nth 5 cdata))
            (setq arc_cx (+ cell_ox (* k Lx)))
            (setq arc_cy cell_oy)
            (command "._-layer" "_s" arc_layer "")
            (entmake (list (cons 0 "Arc") (cons 10 (list arc_cx arc_cy 0))
                           (cons 40 ArcR) (cons 50 Arc_StartA) (cons 51 Arc_EndA)))
          )
        )
      )
      (setq ri (1+ ri))
    )
    (setq k (1+ k))
  )

  (command "._-layer" "_s" label_layer "")
  (setq txt_height 0.060)
  (setq grid_top (* (1- n_rows) cell_gap))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.100 (+ grid_top 0.200) 0))
                 (cons 40 txt_height) (cons 1 "angles L-to-R: 90/80/70/60/50 deg (2um layers)")))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.100 -0.300 0))
                 (cons 40 txt_height) (cons 1 "CRIT ANGLE 90-50 - BAND 2/4  layers 50-99")))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.100 -0.400 0))
                 (cons 40 txt_height) (cons 1 "SET: speed 0.2mm/s | RAISE Z +100um | dia 27um | 500um pitch")))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.100 -0.500 0))
                 (cons 40 txt_height) (cons 1 "XY ORIGIN PRESERVED - straight lean, no recenter")))

  (command "._-layer" "_s" "0" "")
  (princ "\nCriticalAngle_Sweep_B2 complete. Band 2/4, 27um dia.")
  (princ "\n  >>> SCAN SPEED: 0.2 mm/s   RAISE NOZZLE Z: +100um <<<")
  (princ "\n  Features: 20 pillars x 50 layers = 1000")
  (princ)
)

(defun pg-make-layer (lname lcolor / )
  (command "._-layer" "_n" lname "_c" (itoa lcolor) lname "")
)
; End of CriticalAngle_Sweep_B2.lsp