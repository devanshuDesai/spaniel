const samples = {
  "warehouse": {
    "question": "How many workers are visible?",
    "presets": [
      [
        "How many workers are visible?",
        "--count",
        []
      ],
      [
        "What color are their vests?",
        "--choice",
        [
          "orange",
          "yellow",
          "no vest",
          "cannot tell"
        ]
      ],
      [
        "Are both workers right of the tape?",
        "-q",
        []
      ]
    ],
    "frames": [
      {
        "ms": 0,
        "answer": null,
        "other": [
          null,
          null
        ],
        "regions": []
      },
      {
        "ms": 200,
        "answer": null,
        "other": [
          null,
          null
        ],
        "regions": []
      },
      {
        "ms": 400,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 600,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 800,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1000,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1200,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1400,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1600,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": [
          [
            360,
            260,
            392,
            269
          ]
        ]
      },
      {
        "ms": 1800,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": [
          [
            294,
            239,
            351,
            269
          ]
        ]
      },
      {
        "ms": 2000,
        "answer": "1",
        "other": [
          "no vest",
          "no"
        ],
        "regions": [
          [
            256,
            209,
            306,
            261
          ],
          [
            436,
            177,
            479,
            220
          ]
        ]
      },
      {
        "ms": 2200,
        "answer": "1",
        "other": [
          "no vest",
          "no"
        ],
        "regions": [
          [
            227,
            188,
            272,
            233
          ],
          [
            398,
            166,
            444,
            207
          ]
        ]
      },
      {
        "ms": 2400,
        "answer": "1",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            204,
            176,
            244,
            217
          ],
          [
            359,
            155,
            401,
            195
          ]
        ]
      },
      {
        "ms": 2600,
        "answer": "1",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            184,
            157,
            220,
            195
          ],
          [
            326,
            142,
            364,
            179
          ]
        ]
      },
      {
        "ms": 2800,
        "answer": "1",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            162,
            144,
            195,
            178
          ],
          [
            302,
            134,
            335,
            168
          ]
        ]
      },
      {
        "ms": 3000,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            144,
            137,
            172,
            168
          ],
          [
            284,
            121,
            314,
            152
          ]
        ]
      },
      {
        "ms": 3200,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            128,
            124,
            154,
            153
          ],
          [
            264,
            112,
            292,
            141
          ]
        ]
      },
      {
        "ms": 3400,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            118,
            115,
            142,
            141
          ],
          [
            246,
            108,
            270,
            136
          ]
        ]
      },
      {
        "ms": 3600,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            112,
            111,
            133,
            254
          ],
          [
            226,
            100,
            249,
            126
          ]
        ]
      },
      {
        "ms": 3800,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            106,
            101,
            126,
            124
          ],
          [
            212,
            94,
            233,
            119
          ]
        ]
      },
      {
        "ms": 4000,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            100,
            95,
            119,
            116
          ],
          [
            204,
            90,
            223,
            114
          ]
        ]
      },
      {
        "ms": 4200,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            94,
            93,
            112,
            114
          ],
          [
            199,
            84,
            217,
            106
          ]
        ]
      },
      {
        "ms": 4400,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            88,
            88,
            106,
            108
          ],
          [
            190,
            80,
            209,
            101
          ]
        ]
      },
      {
        "ms": 4600,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            86,
            83,
            105,
            102
          ],
          [
            180,
            77,
            198,
            98
          ]
        ]
      },
      {
        "ms": 4800,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            86,
            81,
            105,
            99
          ],
          [
            168,
            73,
            187,
            93
          ]
        ]
      },
      {
        "ms": 5000,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            88,
            79,
            105,
            96
          ],
          [
            166,
            69,
            185,
            87
          ]
        ]
      },
      {
        "ms": 5200,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            90,
            76,
            108,
            265
          ],
          [
            170,
            68,
            189,
            86
          ]
        ]
      },
      {
        "ms": 5400,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            92,
            73,
            111,
            265
          ],
          [
            178,
            65,
            197,
            81
          ]
        ]
      },
      {
        "ms": 5600,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            94,
            72,
            113,
            88
          ],
          [
            186,
            62,
            205,
            77
          ]
        ]
      },
      {
        "ms": 5800,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            94,
            71,
            115,
            265
          ],
          [
            192,
            61,
            210,
            76
          ]
        ]
      },
      {
        "ms": 6000,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            96,
            70,
            113,
            86
          ],
          [
            199,
            60,
            217,
            75
          ]
        ]
      },
      {
        "ms": 6200,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            97,
            68,
            117,
            264
          ],
          [
            206,
            56,
            223,
            71
          ]
        ]
      },
      {
        "ms": 6400,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            102,
            66,
            120,
            254
          ],
          [
            214,
            54,
            231,
            67
          ]
        ]
      },
      {
        "ms": 6600,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            108,
            62,
            126,
            254
          ],
          [
            224,
            53,
            241,
            66
          ]
        ]
      },
      {
        "ms": 6800,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            118,
            62,
            137,
            245
          ],
          [
            236,
            53,
            252,
            66
          ]
        ]
      },
      {
        "ms": 7000,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            132,
            62,
            149,
            236
          ],
          [
            248,
            52,
            265,
            65
          ]
        ]
      },
      {
        "ms": 7200,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            146,
            58,
            163,
            72
          ],
          [
            258,
            50,
            274,
            64
          ]
        ]
      },
      {
        "ms": 7400,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            159,
            56,
            175,
            70
          ],
          [
            267,
            50,
            283,
            64
          ]
        ]
      },
      {
        "ms": 7600,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            173,
            57,
            190,
            70
          ],
          [
            276,
            48,
            291,
            60
          ]
        ]
      },
      {
        "ms": 7800,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            188,
            55,
            205,
            68
          ],
          [
            286,
            47,
            301,
            59
          ]
        ]
      },
      {
        "ms": 8000,
        "answer": "2",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            203,
            52,
            219,
            65
          ],
          [
            298,
            48,
            313,
            61
          ]
        ]
      },
      {
        "ms": 8200,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            218,
            53,
            235,
            66
          ],
          [
            311,
            47,
            327,
            59
          ]
        ]
      },
      {
        "ms": 8400,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            236,
            55,
            251,
            68
          ],
          [
            322,
            46,
            337,
            59
          ]
        ]
      },
      {
        "ms": 8600,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            252,
            53,
            268,
            66
          ],
          [
            332,
            48,
            349,
            60
          ]
        ]
      },
      {
        "ms": 8800,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            268,
            54,
            284,
            67
          ],
          [
            344,
            47,
            359,
            59
          ]
        ]
      },
      {
        "ms": 9000,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            283,
            53,
            301,
            66
          ],
          [
            356,
            45,
            371,
            57
          ]
        ]
      },
      {
        "ms": 9200,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            298,
            51,
            314,
            63
          ],
          [
            368,
            47,
            383,
            58
          ]
        ]
      },
      {
        "ms": 9400,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            312,
            52,
            329,
            65
          ],
          [
            382,
            47,
            397,
            58
          ]
        ]
      },
      {
        "ms": 9600,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            327,
            53,
            345,
            66
          ],
          [
            394,
            47,
            409,
            58
          ]
        ]
      },
      {
        "ms": 9800,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            344,
            52,
            361,
            65
          ],
          [
            404,
            48,
            421,
            59
          ]
        ]
      },
      {
        "ms": 10000,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            358,
            53,
            375,
            65
          ],
          [
            414,
            48,
            429,
            59
          ]
        ]
      },
      {
        "ms": 10200,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            374,
            54,
            391,
            67
          ],
          [
            428,
            47,
            441,
            57
          ]
        ]
      },
      {
        "ms": 10400,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            388,
            52,
            407,
            64
          ],
          [
            440,
            48,
            452,
            59
          ]
        ]
      },
      {
        "ms": 10600,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            404,
            54,
            421,
            67
          ],
          [
            456,
            48,
            464,
            59
          ]
        ]
      },
      {
        "ms": 10800,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            422,
            57,
            439,
            69
          ]
        ]
      },
      {
        "ms": 11000,
        "answer": "2",
        "other": [
          "orange",
          "yes"
        ],
        "regions": [
          [
            438,
            56,
            457,
            68
          ]
        ]
      },
      {
        "ms": 11200,
        "answer": "1",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            450,
            58,
            471,
            70
          ]
        ]
      },
      {
        "ms": 11400,
        "answer": "1",
        "other": [
          "orange",
          "no"
        ],
        "regions": [
          [
            466,
            58,
            479,
            70
          ]
        ]
      },
      {
        "ms": 11600,
        "answer": "1",
        "other": [
          "orange",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 11800,
        "answer": "1",
        "other": [
          "orange",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 12000,
        "answer": "1",
        "other": [
          "orange",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 12200,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 12400,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 12600,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      },
      {
        "ms": 12800,
        "answer": "0",
        "other": [
          "no vest",
          "no"
        ],
        "regions": []
      }
    ]
  },
  "parking": {
    "question": "Is a red car in view?",
    "presets": [
      [
        "Is a red car in view?",
        "-q",
        []
      ],
      [
        "Where is the red car in the frame?",
        "--choice",
        [
          "top",
          "middle",
          "bottom",
          "no car"
        ]
      ]
    ],
    "frames": [
      {
        "ms": 0,
        "answer": null,
        "other": [
          null
        ],
        "regions": []
      },
      {
        "ms": 200,
        "answer": null,
        "other": [
          null
        ],
        "regions": []
      },
      {
        "ms": 400,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 600,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 800,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 1000,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 1200,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 1400,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 1600,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 1800,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 2000,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": [
          [
            210,
            244,
            305,
            269
          ]
        ]
      },
      {
        "ms": 2200,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": [
          [
            206,
            222,
            307,
            269
          ]
        ]
      },
      {
        "ms": 2400,
        "answer": "yes",
        "other": [
          "bottom"
        ],
        "regions": [
          [
            200,
            193,
            311,
            269
          ]
        ]
      },
      {
        "ms": 2600,
        "answer": "yes",
        "other": [
          "bottom"
        ],
        "regions": [
          [
            200,
            173,
            309,
            269
          ]
        ]
      },
      {
        "ms": 2800,
        "answer": "yes",
        "other": [
          "bottom"
        ],
        "regions": [
          [
            200,
            146,
            307,
            269
          ]
        ]
      },
      {
        "ms": 3000,
        "answer": "yes",
        "other": [
          "bottom"
        ],
        "regions": [
          [
            200,
            129,
            307,
            269
          ]
        ]
      },
      {
        "ms": 3200,
        "answer": "yes",
        "other": [
          "bottom"
        ],
        "regions": [
          [
            200,
            105,
            303,
            269
          ]
        ]
      },
      {
        "ms": 3400,
        "answer": "yes",
        "other": [
          "bottom"
        ],
        "regions": [
          [
            200,
            89,
            301,
            269
          ]
        ]
      },
      {
        "ms": 3600,
        "answer": "yes",
        "other": [
          "bottom"
        ],
        "regions": [
          [
            200,
            68,
            297,
            236
          ]
        ]
      },
      {
        "ms": 3800,
        "answer": "yes",
        "other": [
          "middle"
        ],
        "regions": [
          [
            200,
            53,
            293,
            211
          ]
        ]
      },
      {
        "ms": 4000,
        "answer": "yes",
        "other": [
          "middle"
        ],
        "regions": [
          [
            198,
            34,
            289,
            180
          ]
        ]
      },
      {
        "ms": 4200,
        "answer": "yes",
        "other": [
          "middle"
        ],
        "regions": [
          [
            198,
            21,
            287,
            160
          ]
        ]
      },
      {
        "ms": 4400,
        "answer": "yes",
        "other": [
          "middle"
        ],
        "regions": [
          [
            196,
            4,
            281,
            134
          ]
        ]
      },
      {
        "ms": 4600,
        "answer": "yes",
        "other": [
          "middle"
        ],
        "regions": [
          [
            196,
            0,
            279,
            117
          ]
        ]
      },
      {
        "ms": 4800,
        "answer": "yes",
        "other": [
          "top"
        ],
        "regions": [
          [
            196,
            0,
            275,
            95
          ]
        ]
      },
      {
        "ms": 5000,
        "answer": "yes",
        "other": [
          "top"
        ],
        "regions": [
          [
            196,
            0,
            271,
            79
          ]
        ]
      },
      {
        "ms": 5200,
        "answer": "yes",
        "other": [
          "top"
        ],
        "regions": [
          [
            196,
            0,
            267,
            59
          ]
        ]
      },
      {
        "ms": 5400,
        "answer": "yes",
        "other": [
          "top"
        ],
        "regions": [
          [
            194,
            0,
            265,
            46
          ]
        ]
      },
      {
        "ms": 5600,
        "answer": "yes",
        "other": [
          "top"
        ],
        "regions": [
          [
            194,
            0,
            259,
            28
          ]
        ]
      },
      {
        "ms": 5800,
        "answer": "yes",
        "other": [
          "top"
        ],
        "regions": [
          [
            196,
            0,
            255,
            14
          ]
        ]
      },
      {
        "ms": 6000,
        "answer": "yes",
        "other": [
          "top"
        ],
        "regions": []
      },
      {
        "ms": 6200,
        "answer": "yes",
        "other": [
          "top"
        ],
        "regions": []
      },
      {
        "ms": 6400,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 6600,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 6800,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 7000,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 7200,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 7400,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 7600,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      },
      {
        "ms": 7800,
        "answer": "no",
        "other": [
          "no car"
        ],
        "regions": []
      }
    ]
  },
  "conveyor": {
    "question": "Is there a pineapple on the belt?",
    "presets": [
      [
        "Is there a pineapple on the belt?",
        "-q",
        []
      ],
      [
        "Has the pineapple reached the left half?",
        "-q",
        []
      ]
    ],
    "frames": [
      {
        "ms": 0,
        "answer": null,
        "other": [
          null
        ],
        "regions": []
      },
      {
        "ms": 200,
        "answer": null,
        "other": [
          null
        ],
        "regions": []
      },
      {
        "ms": 400,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 600,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 800,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1000,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1200,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1400,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1600,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 1800,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 2000,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 2200,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 2400,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 2600,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 2800,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 3000,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 3200,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 3400,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 3600,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 3800,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": [
          [
            433,
            0,
            479,
            105
          ]
        ]
      },
      {
        "ms": 4000,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": [
          [
            387,
            0,
            448,
            105
          ]
        ]
      },
      {
        "ms": 4200,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            339,
            0,
            400,
            105
          ]
        ]
      },
      {
        "ms": 4400,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            290,
            0,
            350,
            105
          ]
        ]
      },
      {
        "ms": 4600,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            242,
            0,
            302,
            105
          ]
        ]
      },
      {
        "ms": 4800,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            192,
            0,
            253,
            105
          ]
        ]
      },
      {
        "ms": 5000,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            143,
            0,
            204,
            105
          ]
        ]
      },
      {
        "ms": 5200,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": [
          [
            93,
            0,
            154,
            105
          ]
        ]
      },
      {
        "ms": 5400,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": [
          [
            41,
            0,
            105,
            105
          ]
        ]
      },
      {
        "ms": 5600,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": [
          [
            0,
            0,
            61,
            105
          ]
        ]
      },
      {
        "ms": 5800,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": []
      },
      {
        "ms": 6000,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": []
      },
      {
        "ms": 6200,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 6400,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 6600,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 6800,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 7000,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 7200,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 7400,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 7600,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 7800,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 8000,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 8200,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 8400,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 8600,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 8800,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 9000,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 9200,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": [
          [
            457,
            0,
            479,
            105
          ]
        ]
      },
      {
        "ms": 9400,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": [
          [
            414,
            0,
            478,
            105
          ]
        ]
      },
      {
        "ms": 9600,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            363,
            0,
            428,
            105
          ]
        ]
      },
      {
        "ms": 9800,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            313,
            0,
            373,
            105
          ]
        ]
      },
      {
        "ms": 10000,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            263,
            0,
            322,
            105
          ]
        ]
      },
      {
        "ms": 10200,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            209,
            0,
            270,
            105
          ]
        ]
      },
      {
        "ms": 10400,
        "answer": "yes",
        "other": [
          "no"
        ],
        "regions": [
          [
            157,
            0,
            217,
            105
          ]
        ]
      },
      {
        "ms": 10600,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": [
          [
            104,
            0,
            165,
            105
          ]
        ]
      },
      {
        "ms": 10800,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": [
          [
            50,
            0,
            112,
            105
          ]
        ]
      },
      {
        "ms": 11000,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": [
          [
            0,
            0,
            58,
            105
          ]
        ]
      },
      {
        "ms": 11200,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": []
      },
      {
        "ms": 11400,
        "answer": "yes",
        "other": [
          "yes"
        ],
        "regions": []
      },
      {
        "ms": 11600,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      },
      {
        "ms": 11800,
        "answer": "no",
        "other": [
          "no"
        ],
        "regions": []
      }
    ]
  }
};
