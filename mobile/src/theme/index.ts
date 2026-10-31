/**
 * CricLens Design System — Colors, Typography, Spacing
 */

export const Colors = {
  // Brand
  primary: '#1B5E20',       // Cricket green
  primaryLight: '#4CAF50',
  primaryDark: '#003300',
  accent: '#FFC107',        // Gold/amber for highlights

  // Status
  success: '#2E7D32',
  warning: '#F57C00',
  error: '#C62828',
  abstain: '#795548',       // Brown for uncertain/abstain state

  // Neutrals
  background: '#F8F9FA',
  surface: '#FFFFFF',
  surfaceElevated: '#FAFAFA',
  border: '#E0E0E0',

  // Text
  textPrimary: '#212121',
  textSecondary: '#757575',
  textDisabled: '#BDBDBD',
  textOnPrimary: '#FFFFFF',

  // Inference mode badges
  modeMock: '#7B1FA2',
  modeProduction: '#1565C0',

  // Validation status
  unvalidated: '#EF6C00',
} as const;

export const Typography = {
  fontSizeXS: 11,
  fontSizeSM: 13,
  fontSizeMD: 15,
  fontSizeLG: 17,
  fontSizeXL: 22,
  fontSizeXXL: 26,
  fontSizeTitle: 32,

  fontWeightRegular: '400' as const,
  fontWeightMedium: '500' as const,
  fontWeightSemibold: '600' as const,
  fontWeightBold: '700' as const,
} as const;

export const Spacing = {
  xs: 4,
  sm: 8,
  md: 16,
  lg: 24,
  xl: 32,
  xxl: 48,
} as const;

export const BorderRadius = {
  sm: 4,
  md: 8,
  lg: 16,
  xl: 24,
  round: 999,
} as const;

