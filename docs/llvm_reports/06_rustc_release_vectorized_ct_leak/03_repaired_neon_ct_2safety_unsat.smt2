(set-logic QF_ABV)
; benchmark generated from python API
(set-info :status unknown)
(declare-fun pub_x0 () (_ BitVec 64))
(declare-fun pub_x1 () (_ BitVec 64))
(assert
 (let (($x362 (and (distinct pub_x0 pub_x0) true)))
(let (($x1262 (and (distinct pub_x1 pub_x1) true)))
(or $x362 $x1262 $x362))))
(check-sat)
