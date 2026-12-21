// Placeholder configuration for Phase 3 native Android APK packaging via Capacitor.
// Install `@capacitor/core @capacitor/cli @capacitor/android @capacitor/camera` when wrapping.

export interface DRScreenCapacitorConfig {
  appId: string;
  appName: string;
  webDir: string;
  server: {
    androidScheme: 'https' | 'http';
  };
  plugins: {
    Camera: {
      permissions: string[];
    };
  };
}

const config: DRScreenCapacitorConfig = {
  appId: 'org.drscreen.triage',
  appName: 'DRScreen',
  webDir: 'dist',
  server: {
    androidScheme: 'https',
  },
  plugins: {
    Camera: {
      permissions: ['camera', 'photos'],
    },
  },
};

export default config;
