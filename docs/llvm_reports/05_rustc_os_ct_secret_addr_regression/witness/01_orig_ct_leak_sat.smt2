(set-logic QF_ABV)
; benchmark generated from python API
(set-info :status unknown)
(declare-fun pub_x1 () (_ BitVec 64))
(declare-fun pub_x0 () (_ BitVec 64))
(declare-fun secR_x2 () (_ BitVec 64))
(declare-fun secL_x2 () (_ BitVec 64))
(assert
 (let ((?x98 (bvadd pub_x1 (_ bv0 64))))
(let ((?x96 (bvadd pub_x0 (_ bv0 64))))
(let ((?x102 (ite (= (_ bv0 64) (bvand secR_x2 (_ bv1 64))) ?x96 ?x98)))
(let ((?x11 (ite (= (_ bv0 64) (bvand secL_x2 (_ bv1 64))) ?x96 ?x98)))
(and (distinct ?x11 ?x102) true))))))
(check-sat)

