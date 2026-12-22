// Written by site/build_data.py from results/bench/raw and app/demo. Do not edit.
export default {
 "healthy": 0.9497709368366339,
 "hero": {
  "table": {
   "before": null,
   "after": 0.9497709368366339,
   "stop": "HEALTHY"
  },
  "photos": {
   "before": 0.9370927796071915,
   "after": 0.946499062152163,
   "stop": "ESCALATED"
  },
  "answers": {
   "before": 0.9326813464986068,
   "after": 0.939166509967054,
   "stop": "HEALTHY"
  },
  "titles": {
   "before": 0.9291931562733431,
   "after": 0.9292739783304551,
   "stop": "ESCALATED"
  }
 },
 "faults": [
  {
   "pipe": "photos",
   "words": "A quarter of the photos are ruined.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": -27
  },
  {
   "pipe": "photos",
   "words": "Three in ten photos are missing.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": -20
  },
  {
   "pipe": "photos",
   "words": "Three in ten photos have the wrong tint.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 16
  },
  {
   "pipe": "photos",
   "words": "Six kinds of clothes have a stamp in the corner.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 41
  },
  {
   "pipe": "photos",
   "words": "Red and blue are swapped in three in ten photos.",
   "secret": true,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": null
  },
  {
   "pipe": "titles",
   "words": "Four in ten titles are missing.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 0
  },
  {
   "pipe": "titles",
   "words": "One kind of clothes has Spanish titles.",
   "secret": true,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 15
  },
  {
   "pipe": "titles",
   "words": "Three in ten titles are only filler text.",
   "secret": true,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 22
  },
  {
   "pipe": "table",
   "words": "A column has a new name, and training crashes.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": true,
   "back": 100
  },
  {
   "pipe": "table",
   "words": "A whole column is empty.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 5
  },
  {
   "pipe": "table",
   "words": "The years are stored as words, not numbers.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": null
  },
  {
   "pipe": "table",
   "words": "A column gives the right answer away.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 44
  },
  {
   "pipe": "table",
   "words": "Nine in ten women's items are gone.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": -2
  },
  {
   "pipe": "table",
   "words": "Items kept for checking were copied into training.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": null
  },
  {
   "pipe": "table",
   "words": "Half of the years have only two digits.",
   "secret": true,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 0
  },
  {
   "pipe": "table",
   "words": "Colour and season are swapped in half.",
   "secret": true,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": null
  },
  {
   "pipe": "table",
   "words": "Half of the years are five too high.",
   "secret": true,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": null
  },
  {
   "pipe": "answers",
   "words": "One in five answers is wrong.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 21
  },
  {
   "pipe": "answers",
   "words": "Three kinds of clothes have almost no examples left.",
   "secret": false,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 33
  },
  {
   "pipe": "answers",
   "words": "Some items appear twice with different answers.",
   "secret": true,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 0
  },
  {
   "pipe": "answers",
   "words": "Three in ten answers slipped to the next kind.",
   "secret": true,
   "found": 3,
   "runs": 3,
   "restored": false,
   "back": 34
  }
 ],
 "back": {
  "seen": 17,
  "unseen": 26
 }
}
