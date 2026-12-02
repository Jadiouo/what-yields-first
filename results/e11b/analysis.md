```
E11b: split form, weight 1 (rates on E11's primary ruler; paired seeds 102000-102099)
  amr-rendezvous-N20     body_contact M5 0.99 split1 0.98 w.3 0.73 | delta1 +0.26 f 0.04 -> weight effect | McNemar split1-M5 p=1, split1-w.3 p=6e-08 | curve from split1 0.98 0.73 0.27 0.04 0.00 shape=gradual max rise -0.04
  amr-lattice-N10        body_contact M5 0.53 split1 0.31 w.3 0.11 | delta1 +0.42 f 0.52 -> both | McNemar split1-M5 p=4.8e-07, split1-w.3 p=1.9e-06 | curve from split1 0.31 0.11 0.01 0.00 0.00 shape=threshold max rise -0.00
  drone-rendezvous-N10   below_083    M5 1.00 split1 0.99 w.3 0.96 | delta1 +0.04 f nan -> no first-step drop, not read | McNemar split1-M5 p=1, split1-w.3 p=0.25 | curve from split1 0.99 0.96 0.86 0.69 0.37 shape=threshold max rise -0.03
  drone-rendezvous-N20   below_083    M5 1.00 split1 1.00 w.3 1.00 | delta1 +0.00 f nan -> no first-step drop, not read | McNemar split1-M5 p=1, split1-w.3 p=1 | curve from split1 1.00 1.00 1.00 1.00 0.99 shape=no effect max rise -0.00
  drone-lattice-N10      below_083    M5 0.99 split1 0.97 w.3 0.98 | delta1 +0.01 f nan -> no first-step drop, not read | McNemar split1-M5 p=0.5, split1-w.3 p=1 | curve from split1 0.97 0.98 0.90 0.64 0.36 shape=gradual max rise +0.01
```
