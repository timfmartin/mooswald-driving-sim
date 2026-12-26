/** Places to start from, each in the right-hand lane of a main road. Heading as in vehicle.ts. */
export interface Start { id: string; name: string; x: number; z: number; yaw: number }
export const STARTS: Start[] = [
  { id: 'elsaesser', name: 'Elsässer Straße, to the south-east', x: -141.56, z: -15.55, yaw: .895 },
  { id: 'padua', name: 'Paduaallee, to the south-west', x: -394.24, z: -239.95, yaw: -.693 },
  { id: 'padua-north', name: 'Paduaallee, to the north', x: -905.33, z: 563.59, yaw: 2.704 },
  { id: 'granada', name: 'Granadaallee, to the south-west', x: 278.3, z: -940.46, yaw: -.906 },
  { id: 'suwon', name: 'Suwonallee, to the north', x: 949.67, z: -271.71, yaw: -2.809 },
  { id: 'sundgau', name: 'Sundgauallee, to the north-west', x: -556.68, z: 883.24, yaw: -2.267 },
];
