(set-logic QF_ABV)
; benchmark generated from python API
(set-info :status unknown)
(declare-fun pub_x1 () (_ BitVec 64))
(declare-fun pub_x0 () (_ BitVec 64))
(declare-fun secR_x2 () (_ BitVec 64))
(declare-fun secL_x2 () (_ BitVec 64))
(assert
 (let ((?x585 (ite (= (_ bv0 32) (bvand ((_ extract 31 0) secR_x2) (_ bv1 32))) pub_x0 pub_x1)))
(let ((?x224 (ite (= (_ bv0 32) (bvand ((_ extract 31 0) secL_x2) (_ bv1 32))) pub_x0 pub_x1)))
(and (distinct ?x224 ?x585) true))))
(check-sat)
